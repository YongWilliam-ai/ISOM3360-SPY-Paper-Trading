"""ISOM3360 v4: timestamp-gated probability research and hypothetical fills.

No exchange client, signing, or order execution. Historical quote proxies are
not executable prices. Open positions are marked at cost, not market value.
"""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["price_distance_pct", "return_1d", "return_5d", "return_20d",
            "realized_vol_20d", "vix_level", "treasury_3m_rate", "log_moneyness",
            "abs_log_moneyness", "moneyness_z_vix", "moneyness_z_rv", "bs_prob_vix",
            "bs_prob_rv", "market_yes_price", "market_logit", "pm_minus_bs_vix",
            "market_quote_age_hours"]
SET_D = ["moneyness_z_vix", "bs_prob_vix9d", "bs_prob_vix", "vol_term_slope_30d_3m", "implied_option_skew",
         "bs_prob_skew_adj", "market_logit", "return_5d", "abs_log_moneyness", "vol_term_slope_9d_30d"]
REQUIRED = ["market_id", "prediction_timestamp", "settlement_datetime", "market_price_timestamp",
            "market_yes_price", "strike_price", "spy_price_at_prediction", "realized_vol_20d",
            "vix_level", "return_1d", "return_5d", "return_20d", "treasury_3m_rate"]
MODELS = {"Ridge logistic (v3 family)": lambda: LogisticRegression(C=0.5, max_iter=2000, random_state=42),
          "Random forest (v3 family)": lambda: RandomForestClassifier(n_estimators=150, max_depth=3,
                         min_samples_leaf=20, random_state=42, n_jobs=1)}

@dataclass(frozen=True)
class Config:
    capital: float = 10000.0
    min_net_edge: float = .05
    cost_per_share: float = .01
    trade_fraction: float = .005
    max_open_fraction: float = .05
    max_settlement_fraction: float = .03
    max_quote_age_hours: float = 6.0
    legacy_label_delay_hours: float = 48.0

def _utc(s):
    return pd.to_datetime(s, utc=True, errors="coerce")

def normalize(frame, *, legacy=False, resolved=True, config=Config()):
    """Fail closed on bad timestamps. Legacy v3 inputs are explicitly provisional."""
    d = frame.copy()
    missing = [c for c in REQUIRED if c not in d]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    for c in ("prediction_timestamp", "settlement_datetime", "market_price_timestamp"):
        d[c] = _utc(d[c])
    if "feature_asof_timestamp" not in d:
        if not legacy:
            raise ValueError("Strict mode requires feature_asof_timestamp; do not invent availability timestamps.")
        d["feature_asof_timestamp"] = d.prediction_timestamp
    d["feature_asof_timestamp"] = _utc(d.feature_asof_timestamp)
    if resolved:
        if "outcome_yes" not in d:
            raise ValueError("Missing outcome_yes")
        d["outcome_yes"] = pd.to_numeric(d.outcome_yes, errors="coerce")
        if "label_available_timestamp" not in d:
            if not legacy:
                raise ValueError("Strict mode requires observed label_available_timestamp.")
            d["label_available_timestamp"] = d.settlement_datetime + pd.Timedelta(hours=config.legacy_label_delay_hours)
        d["label_available_timestamp"] = _utc(d.label_available_timestamp)
    for c in set(REQUIRED) - {"market_id", "prediction_timestamp", "settlement_datetime", "market_price_timestamp"}:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["yes_ask", "no_ask", "yes_ask_size", "no_ask_size", "bs_prob_vix9d"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["market_id"] = d.market_id.astype(str)
    age = (d.prediction_timestamp - d.market_price_timestamp).dt.total_seconds() / 3600
    horizon = (d.settlement_datetime - d.prediction_timestamp).dt.total_seconds() / 3600
    valid = (age.between(0, config.max_quote_age_hours) & horizon.between(23, 25)
             & (d.feature_asof_timestamp <= d.prediction_timestamp)
             & d.market_yes_price.between(.001, .999)
             & d.spy_price_at_prediction.gt(0) & d.strike_price.gt(0)
             & d.realized_vol_20d.gt(0) & d.vix_level.gt(0)
             & d.market_id.ne("") & d.market_id.ne("nan"))
    if resolved:
        valid &= d.outcome_yes.isin([0,1]) & (d.label_available_timestamp >= d.settlement_datetime)
    d["market_quote_age_hours"] = age
    d["horizon_hours"] = horizon
    d = d.loc[valid].copy().sort_values(["prediction_timestamp", "market_id"])
    # Never select duplicate observations by outcome. Keep the first observed snapshot.
    d = d.drop_duplicates("market_id", keep="first").reset_index(drop=True)
    if d.empty:
        raise ValueError("No valid observations after timestamp/price gates. Expected 24h ±1h horizon.")
    d["settlement_date"] = d.settlement_datetime.dt.tz_convert("America/New_York").dt.date.astype(str)
    d["data_quality"] = "LEGACY_PROXY" if legacy else "TIMESTAMP_ASSERTED"
    return d

def features(d):
    """Fixed v3-derived features; no dataset-wide feature selection or regime fitting."""
    x = d.copy()
    s, k = x.spy_price_at_prediction, x.strike_price
    rv, iv = x.realized_vol_20d.clip(lower=.02), (x.vix_level/100).clip(lower=.05)
    t = x.horizon_hours / (365.25 * 24)
    rf = x.treasury_3m_rate
    m = np.log(s/k)
    x["price_distance_pct"] = (s-k)/k
    x["log_moneyness"] = m
    x["abs_log_moneyness"] = abs(m)
    x["moneyness_z_vix"] = m/(iv*np.sqrt(t))
    x["moneyness_z_rv"] = m/(rv*np.sqrt(t))
    x["bs_prob_vix"] = ndtr((m+(rf-.5*iv**2)*t)/(iv*np.sqrt(t)))
    x["bs_prob_rv"] = ndtr((m+(rf-.5*rv**2)*t)/(rv*np.sqrt(t)))
    pm = x.market_yes_price.clip(.005,.995)
    x["market_logit"] = np.log(pm/(1-pm))
    x["pm_minus_bs_vix"] = x.market_yes_price-x.bs_prob_vix
    if all(c in x for c in ["vix9d_level","vix3m_level","skew_index"]):
        v9=pd.to_numeric(x.vix9d_level,errors='coerce').fillna(x.vix_level)/100
        v3=pd.to_numeric(x.vix3m_level,errors='coerce').fillna(x.vix_level)/100
        skew=pd.to_numeric(x.skew_index,errors='coerce').fillna(130.)
        d2=(m+(rf-.5*v9**2)*t)/(v9.clip(lower=.05)*np.sqrt(t))
        x['bs_prob_vix9d']=ndtr(d2)
        x['implied_option_skew']=-(skew-100)/10
        x['bs_prob_skew_adj']=np.clip(x.bs_prob_vix9d-x.implied_option_skew/6*(d2**2-1)*np.exp(-d2**2/2)/np.sqrt(2*np.pi)*.15,.0001,.9999)
        x['vol_term_slope_9d_30d']=v9/iv
        x['vol_term_slope_30d_3m']=iv/v3.clip(lower=.05)
    return x

def make_model(name):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("classifier", MODELS[name]())])

def purged_split(d, train_fraction=.7):
    days = sorted(d.settlement_date.unique())
    if len(days) < 15:
        raise ValueError("Need at least 15 distinct settlement dates; 60+ preferred.")
    cutoff = days[int(len(days)*train_fraction)]
    test = d[d.settlement_date >= cutoff].copy()
    first_prediction = test.prediction_timestamp.min()
    train = d[(d.settlement_date < cutoff) & (d.label_available_timestamp < first_prediction)].copy()
    if train.empty or train.outcome_yes.nunique() < 2:
        raise ValueError("Insufficient already-resolved training data after purging.")
    return train, test, first_prediction

def expanding_folds(train):
    days = sorted(train.settlement_date.unique())
    for block in np.array_split(np.asarray(days[ max(5,len(days)//3): ]), 5):
        if not len(block):
            continue
        val = train[train.settlement_date.isin(block)]
        cutoff = val.prediction_timestamp.min()
        tr = train[(train.settlement_date < block[0]) & (train.label_available_timestamp < cutoff)]
        if len(tr) >= 20 and tr.outcome_yes.nunique()==2:
            yield tr, val

def select_and_fit(train, cols=FEATURES):
    # Model selection is based only on fold validation outputs; no test data.
    cv = {}
    for name in MODELS:
        errors = []
        for tr, va in expanding_folds(train):
            fit = make_model(name).fit(tr[cols], tr.outcome_yes.astype(int))
            probs = fit.predict_proba(va[cols])[:,1]
            sq = pd.DataFrame({"date":va.settlement_date.to_numpy(), "err":(probs-va.outcome_yes.to_numpy())**2})
            errors.extend(sq.groupby("date").err.mean().tolist())
        cv[name] = float(np.mean(errors)) if errors else None
    usable = {k:v for k,v in cv.items() if v is not None}
    if not usable:
        raise ValueError("Not enough purged expanding folds; collect more independent settlement dates.")
    name = min(usable, key=usable.get)
    return name, make_model(name).fit(train[cols], train.outcome_yes.astype(int)), cv

def _number(x):
    try:
        return float(x) if np.isfinite(float(x)) else None
    except (TypeError, ValueError):
        return None

def propose(row, p, equity, cfg, *, allow_proxy):
    """Hypothetical one-share-quote fill model, never an exchange order."""
    choices = []
    for side, prob in [("YES", p), ("NO", 1-p)]:
        ask = _number(row.get(f"{side.lower()}_ask"))
        size = _number(row.get(f"{side.lower()}_ask_size"))
        quality = "BOOK_ASK"
        if ask is None or size is None:
            if not allow_proxy:
                continue
            ask = row.market_yes_price if side == "YES" else 1-row.market_yes_price
            size, quality = math.inf, "HISTORICAL_PRICE_PROXY"
        unit = ask + cfg.cost_per_share
        if not 0 < ask < 1 or not 0 < unit < 1 or size <= 0:
            continue
        edge = prob - unit
        if edge >= cfg.min_net_edge:
            choices.append((edge, side, unit, size, quality))
    if not choices:
        return None
    edge, side, unit, size, quality = max(choices)
    return dict(side=side, net_edge=edge, unit_cost=unit, quote_quality=quality,
                max_shares=min(size, equity*cfg.trade_fraction/unit))

def replay(d, probs, cfg=Config(), *, allow_proxy=True):
    """Event ordering: predict, reserve cash, settle only at label availability.

    No forward use of payout data in position sizing; all metrics are based on
    cost-basis equity between settlements, so intraday marked drawdown is unknown.
    """
    d=d.copy().assign(p_hat=np.asarray(probs))
    cash=float(cfg.capital); pending={}; trades=[]; events=[]
    event_times = sorted(set(d.prediction_timestamp) | set(d.label_available_timestamp))
    by_entry = {t:g for t,g in d.groupby("prediction_timestamp")}
    for t in event_times:
        for key,pos in list(pending.items()):
            if pos["resolved_at"] <= t:
                # Payout is revealed only now.
                winner = int(pos["outcome_yes"]) == int(pos["side"] == "YES")
                payout=pos["shares"] if winner else 0.0
                cash += payout
                trades.append({**pos,"payout":payout,"pnl":payout-pos["cost"],"win":bool(winner)})
                del pending[key]
        if t in by_entry:
            grp=by_entry[t]
            for _,r in grp.sort_values("market_id").iterrows():
                if not np.isfinite(r.p_hat) or r.market_id in pending:
                    continue
                locked=sum(pos["cost"] for pos in pending.values())
                equity=cash+locked
                fill=propose(r, float(r.p_hat), equity, cfg, allow_proxy=allow_proxy)
                if fill is None:
                    continue
                same_date=sum(pos["cost"] for pos in pending.values() if pos["settlement_date"]==r.settlement_date)
                budget=max(0,min(cash, equity*cfg.max_open_fraction-locked,
                                 equity*cfg.max_settlement_fraction-same_date))
                shares=min(fill["max_shares"],budget/fill["unit_cost"])
                if shares < .01:
                    continue
                cost=shares*fill["unit_cost"];cash-=cost
                pending[r.market_id]={**fill,"market_id":r.market_id,"opened_at":t,"resolved_at":r.label_available_timestamp,
                    "settlement_date":r.settlement_date,"shares":shares,"cost":cost,"probability":float(r.p_hat),"outcome_yes":int(r.outcome_yes)}
        locked=sum(p["cost"] for p in pending.values())
        events.append(dict(timestamp=t,cash=cash,locked=locked,equity=cash+locked,open_positions=len(pending)))
    return pd.DataFrame(trades), pd.DataFrame(events)

def metrics(trades, events, start=10000):
    if events.empty:
        return {}, pd.DataFrame()
    e=events.set_index("timestamp").sort_index()
    daily=e[["equity"]].resample("D").last().ffill()
    daily["return"]=daily.equity.pct_change();daily.iloc[0,daily.columns.get_loc("return")]=daily.equity.iloc[0]/start-1
    peak=np.maximum.accumulate(np.r_[start,daily.equity.to_numpy()])[1:]
    daily["drawdown"]=daily.equity/peak-1
    r=daily["return"].to_numpy(); n=len(r)
    sd=np.std(r,ddof=1) if n>1 else 0
    downside=np.sqrt(np.mean(np.minimum(r,0)**2))
    pnl=float(daily.equity.iloc[-1]-start)
    gains=float(trades.loc[trades.pnl>0,"pnl"].sum()) if not trades.empty else 0
    losses=float(-trades.loc[trades.pnl<0,"pnl"].sum()) if not trades.empty else 0
    deployed=float(trades.cost.sum()) if not trades.empty else 0
    out={"starting_capital":start,"ending_equity":float(daily.equity.iloc[-1]),"pnl":pnl,
         "portfolio_roi_pct":100*pnl/start,"return_on_deployed_pct":100*pnl/deployed if deployed else None,
         "realized_mdd_pct":-100*float(daily.drawdown.min()),"event_realized_mdd_pct":float(-100*np.min(e.equity.to_numpy()/np.maximum.accumulate(np.r_[start,e.equity.to_numpy()])[1:]+(-1))),
         "sharpe_daily_365":float(np.mean(r)/sd*np.sqrt(365)) if sd>0 else None,
         "sortino_daily_365":float(np.mean(r)/downside*np.sqrt(365)) if downside>0 else None,
         "annualized_return_pct":100*((daily.equity.iloc[-1]/start)**(365/n)-1) if n>=30 else None,
         "n_trades":len(trades),"win_rate_pct":100*float(trades.win.mean()) if len(trades) else None,
         "profit_factor":gains/losses if losses>0 else None,"gross_profit":gains,"gross_loss":losses,
         "turnover_x":deployed/start,"deployed_capital":deployed,"calendar_days":n,
         "max_reserved_pct":float(100*(e.locked/e.equity).max())}
    return out,daily.reset_index()

def forecast_scores(d, p):
    y=d.outcome_yes.to_numpy();p=np.asarray(p);mask=np.isfinite(p)
    y=y[mask];p=p[mask].clip(1e-6,1-1e-6)
    if not len(y):return {}
    pm=d.market_yes_price.to_numpy()[mask]; b=brier_score_loss(y,p); bp=brier_score_loss(y,pm)
    ece=0.; bins=[]
    for lo in np.linspace(0,0.9,10):
        m=(p>=lo)&(p<lo+.1 if lo<.9 else p<=1)
        if m.sum():
            a=float(y[m].mean());pred=float(p[m].mean());ece+=m.mean()*abs(a-pred)
            bins.append(dict(predicted=pred,observed=a,n=int(m.sum())))
    diffs=pd.DataFrame({'date':d.settlement_date.to_numpy()[mask], 'delta':(pm-y)**2-(p-y)**2}).groupby('date').delta.mean().to_numpy()
    rng=np.random.default_rng(42); boot=rng.choice(diffs,size=(1000,len(diffs)),replace=True).mean(axis=1)
    return {"brier":b,"brier_skill_pct":100*(1-b/bp) if bp>0 else None,"log_loss":log_loss(y,p,labels=[0,1]),
            "auc":roc_auc_score(y,p) if len(np.unique(y))==2 else None,"accuracy_pct":100*accuracy_score(y,p>=.5),"ece":ece,"calibration":bins,
            "date_mean_brier_improvement":float(diffs.mean()),"date_bootstrap_95_ci":[float(z) for z in np.quantile(boot,[.025,.975])]}

def backtest(frame, cfg=Config(), *, legacy=False):
    d=features(normalize(frame, legacy=legacy, config=cfg))
    tr,te,cutoff=purged_split(d)
    # V3 Set D is an explicit, fixed specification here, not a rerun of its
    # leaky L1 search. For independent future data, freeze before observing labels.
    cols=SET_D if all(c in tr for c in SET_D) else FEATURES
    name,model,cv=select_and_fit(tr,cols)
    p=model.predict_proba(te[cols])[:,1]
    benchmarks={name:p,"Polymarket price":te.market_yes_price.to_numpy(),"BS N(d2) VIX":te.bs_prob_vix.to_numpy(),
                "BS N(d2) realized vol":te.bs_prob_rv.to_numpy(),"Historical base rate":np.repeat(tr.outcome_yes.mean(),len(te))}
    if "bs_prob_vix9d" in te and te.bs_prob_vix9d.notna().all():
        benchmarks["VIX9D N(d2) (input)"]=te.bs_prob_vix9d.to_numpy()
    results={}; primary=None
    for key,probs in benchmarks.items():
        trades,events=replay(te,probs,cfg,allow_proxy=legacy)
        stats,daily=metrics(trades,events,cfg.capital)
        results[key]={**stats,**forecast_scores(te,probs)}
        if key==name:primary=(trades,events,daily)
    sensitivity=[]
    for c in [0,.005,.01,.02,.03,.05]:
        settings=Config(**{**cfg.__dict__,"cost_per_share":c})
        a,b=replay(te,p,settings,allow_proxy=legacy)
        result,_=metrics(a,b,cfg.capital)
        sensitivity.append({"cost_per_share":c,"roi_pct":result["portfolio_roi_pct"],"n_trades":result["n_trades"]})
    return {"model_name":name,"model":model,"columns":cols,"cv":cv,"train":tr,"test":te,"cutoff":cutoff,
            "results":results,"primary":primary,"cost_sensitivity":sensitivity,"quality":"LEGACY_PROXY" if legacy else "TIMESTAMP_ASSERTED"}

def cached_price_replay(frame, cfg=Config()):
    """Bundle cache does not preserve quote timestamps, financial features or label arrival.
    An explicitly provisional, price-only recalibration experiment (NOT original RF).
    """
    d=frame.copy()
    for c in ['settlement_datetime','prediction_timestamp']:d[c]=_utc(d[c])
    d['market_yes_price']=pd.to_numeric(d.market_yes_price,errors='coerce')
    d['outcome_yes']=pd.to_numeric(d.outcome_yes,errors='coerce')
    if 'api_err' in d:d=d[~d.api_err.astype(str).str.lower().isin(['true','1'])]
    d=d[d.market_yes_price.between(.001,.999)&d.outcome_yes.isin([0,1])&
        ((d.settlement_datetime-d.prediction_timestamp).dt.total_seconds()/3600).between(23,25)].copy()
    d['market_id']=d.market_id.astype(str);d=d.sort_values('prediction_timestamp').drop_duplicates('market_id')
    d['settlement_date']=d.settlement_datetime.dt.tz_convert('America/New_York').dt.date.astype(str)
    d['label_available_timestamp']=d.settlement_datetime+pd.Timedelta(hours=cfg.legacy_label_delay_hours)
    d['market_logit']=np.log(d.market_yes_price/(1-d.market_yes_price))
    tr,te,cutoff=purged_split(d)
    model=make_model('Ridge logistic (v3 family)').fit(tr[['market_logit']],tr.outcome_yes.astype(int))
    p=model.predict_proba(te[['market_logit']])[:,1]
    name='Price-only logistic recalibration (NOT v3 RF)'
    results={};primary=None
    for label,ps in [(name,p),('Polymarket price',te.market_yes_price.to_numpy()),('Historical base rate',np.repeat(tr.outcome_yes.mean(),len(te)))]:
        trades,events=replay(te,ps,cfg,allow_proxy=True);m,daily=metrics(trades,events,cfg.capital);results[label]={**m,**forecast_scores(te,ps)}
        if label==name:primary=(trades,events,daily)
    costs=[]
    for c in [0,.005,.01,.02,.03,.05]:
        a,b=replay(te,p,Config(**{**cfg.__dict__,'cost_per_share':c}),allow_proxy=True);z,_=metrics(a,b,cfg.capital)
        costs.append(dict(cost_per_share=c,roi_pct=z['portfolio_roi_pct'],n_trades=z['n_trades']))
    return dict(model_name=name,model=model,columns=['market_logit'],cv={},train=tr,test=te,cutoff=cutoff,
                results=results,primary=primary,cost_sensitivity=costs,quality='CACHE_PROVISIONAL')

def demo_dataset(seed=2026, n_dates=100):
    """Entirely synthetic, deliberately not market evidence."""
    rng=np.random.default_rng(seed);rows=[];spot=600.
    for i,date in enumerate(pd.bdate_range("2025-01-02",periods=n_dates,tz="UTC")):
        expiry=date+pd.Timedelta(hours=21); anchor=expiry-pd.Timedelta(hours=24)
        rv=.16+rng.uniform(0,.09); iv=rv+.03; terminal=spot*np.exp(rng.normal(0,rv/np.sqrt(252)))
        for strike in np.arange(round(spot/3)*3-9,round(spot/3)*3+10,3):
            prob=ndtr(math.log(spot/strike)/(iv/np.sqrt(365.25)))
            mid=float(np.clip(prob+rng.normal(0,.055),.025,.975))
            rows.append(dict(market_id=f"DEMO-{i}-{strike}",prediction_timestamp=anchor,settlement_datetime=expiry,
                market_price_timestamp=anchor-pd.Timedelta(minutes=5),feature_asof_timestamp=anchor-pd.Timedelta(minutes=15),
                label_available_timestamp=expiry+pd.Timedelta(hours=3),market_yes_price=mid,strike_price=strike,
                spy_price_at_prediction=spot,realized_vol_20d=rv,vix_level=100*iv,return_1d=rng.normal(0,.01),
                return_5d=rng.normal(0,.025),return_20d=rng.normal(0,.05),treasury_3m_rate=.04,
                yes_ask=min(mid+.015,.99),no_ask=min(1-mid+.015,.99),yes_ask_size=1000,no_ask_size=1000,
                outcome_yes=int(terminal>strike)))
        spot=terminal
    return pd.DataFrame(rows)
