"""Manually refreshed, local-only prospective paper ledger. No trading API."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from engine import Config, normalize, features, FEATURES, propose, metrics

def now_utc(): return pd.Timestamp.now(tz="UTC")

class PaperLedger:
    def __init__(self, path, cfg=Config()):
        self.path=Path(path); self.cfg=cfg
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {
            "cash":cfg.capital,"positions":{},"closed":[],"predictions":[],"events":[],"model_id":None}

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp'); tmp.write_text(json.dumps(self.state,indent=2,allow_nan=False)); tmp.replace(self.path)

    def update_event(self,t):
        locked=sum(x['cost'] for x in self.state['positions'].values())
        self.state['events'].append(dict(timestamp=str(t),cash=self.state['cash'],locked=locked,
                  equity=self.state['cash']+locked,open_positions=len(self.state['positions'])))

    def capture(self,frame,model,model_id,trained_at,columns=FEATURES):
        """Accept only freshly timestamped snapshots, one prediction per market.
        Feature timestamps asserted by operator; book depth/ask mandatory for fills.
        """
        now=now_utc(); d=features(normalize(frame,legacy=False,resolved=False,config=self.cfg))
        if self.state['model_id'] not in [None,model_id]:
            raise ValueError('Ledger is locked to a different frozen model. Use a new ledger directory.')
        if ((d.prediction_timestamp < now-pd.Timedelta(minutes=10)) | (d.prediction_timestamp > now) |
            (d.prediction_timestamp <= trained_at) | (d.market_price_timestamp < now-pd.Timedelta(minutes=10))).any():
            raise ValueError('Forward snapshot must be current (<=10 minutes old), after model freeze, and not in the future.')
        p=model.predict_proba(d[columns])[:,1]
        self.state['model_id']=model_id
        seen={x['market_id'] for x in self.state['predictions']}
        for (_,r),prob in zip(d.iterrows(),p):
            if r.market_id in seen: continue
            seen.add(r.market_id)
            s=self.state;locked=sum(x['cost'] for x in s['positions'].values());eq=s['cash']+locked
            fill=propose(r,float(prob),eq,self.cfg,allow_proxy=False)
            rec=dict(market_id=r.market_id,prediction_timestamp=str(r.prediction_timestamp),settlement_datetime=str(r.settlement_datetime),
                     p_hat=float(prob),market_yes_price=float(r.market_yes_price),status='NO_SIMULATED_FILL',model_id=model_id)
            if fill:
                date_locked=sum(x['cost'] for x in s['positions'].values() if x['settlement_date']==r.settlement_date)
                budget=max(0,min(s['cash'],eq*self.cfg.max_open_fraction-locked,eq*self.cfg.max_settlement_fraction-date_locked))
                shares=min(fill['max_shares'],budget/fill['unit_cost'])
                if shares>=.01:
                    cost=shares*fill['unit_cost'];s['cash']-=cost
                    s['positions'][r.market_id]={**fill,'market_id':r.market_id,'settlement_date':r.settlement_date,
                        'settlement_datetime':str(r.settlement_datetime),'opened_at':str(now),'cost':cost,'shares':shares}
                    rec['status']='HYPOTHETICAL_FILL';rec['side']=fill['side'];rec['cost']=cost
            s['predictions'].append(rec)
        self.update_event(now);self.save();return self.summary()

    def settle(self,frame):
        now=now_utc(); required={'market_id','outcome_yes','label_available_timestamp','evidence'}
        if not required.issubset(frame): raise ValueError('Settlement CSV needs '+', '.join(sorted(required)))
        pending=[];seen=set()
        for _,r in frame.iterrows():
            key=str(r.market_id); t=pd.to_datetime(r.label_available_timestamp,utc=True,errors='coerce')
            pred=next((x for x in self.state['predictions'] if x['market_id']==key),None)
            if pred is None or 'outcome_yes' in pred or key in seen: continue
            if pd.isna(t) or t>now or t<pd.Timestamp(pred['settlement_datetime']) or str(r.evidence).strip() in ('','nan') or r.outcome_yes not in [0,1]:
                raise ValueError('Invalid resolution timestamp, evidence, or binary outcome for '+key)
            seen.add(key);pending.append((key,pred,int(r.outcome_yes),str(t),str(r.evidence)))
        for key,pred,y,t,evidence in pending:
            pred.update(outcome_yes=y,label_available_timestamp=t,evidence=evidence)
            pos=self.state['positions'].pop(key,None)
            if pos:
                win=(y==int(pos['side']=='YES')); payout=pos['shares'] if win else 0.
                self.state['cash']+=payout
                self.state['closed'].append({**pos,'win':win,'payout':payout,'pnl':payout-pos['cost'],'resolved_at':str(now),'evidence':evidence})
        self.update_event(now);self.save();return self.summary()

    def summary(self):
        events=pd.DataFrame(self.state['events']);trades=pd.DataFrame(self.state['closed'])
        if not events.empty: events['timestamp']=pd.to_datetime(events.timestamp,utc=True)
        stats,_=metrics(trades,events,self.cfg.capital)
        closed=[x for x in self.state['predictions'] if 'outcome_yes' in x]
        if closed:
            stats['forward_brier']=float(np.mean([(x['p_hat']-x['outcome_yes'])**2 for x in closed]))
            stats['forward_pm_brier']=float(np.mean([(x['market_yes_price']-x['outcome_yes'])**2 for x in closed]))
        return {'metrics':stats,'ledger':self.state}
