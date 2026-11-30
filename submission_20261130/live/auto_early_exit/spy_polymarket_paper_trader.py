#!/usr/bin/env python3
"""
ISOM3360 Live Paper-Trading Simulator — Exact v3 Colab Strategy
===============================================================
Implements the exact strategy from ISOM3360_SPY_Polymarket_Quant_v3.ipynb:
  - Model      : Random Forest [Lec 6] (n_estimators=150, max_depth=3, min_samples_leaf=20)
                 trained on the exact 10 L1-selected Set D features from historical
                 resolved Polymarket SPY close-above contracts + SPY/VIX/VIX9D/VIX3M/SKEW/FRED.
                 (Optional: --strategy vix9d for Benchmark: SPY Options VIX9D N(d2),
                            --strategy call_spread for Cell 13 Breeden-Litzenberger call spread)
  - Entry Rule : edge = p_hat - pm; BUY_YES if edge > tau* (0.01), BUY_NO if -edge > tau* (0.01)
  - Friction   : cost_per_share = 0.01 (1% fee/slippage buffer) on live CLOB best ask
  - Sizing     : Quarter-Kelly (0.25x) with 5% max daily correlated-risk cap per expiry date
  - Automation : Runs NONSTOP; auto-trades during US market hours (09:30-16:00 ET Mon-Fri),
                 auto-settles resolved contracts after close, standby when closed.
  - Controls   : Press [q] to QUIT cleanly | [s] for P&L STATUS | [r] to SCAN NOW

NO REAL ORDERS ARE PLACED. All paper trades are logged locally to:
    ./paper_trading_data/paper_trades_ledger.csv

Quick Start:
    python3 /Users/ahhyeung/Desktop/Isom3360/spy_polymarket_paper_trader.py
"""

import argparse
import ast
import json
import math
import pickle
import re
import select
import sys
import termios
import time
import tty
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance is not installed. Run: pip3 install requests pandas numpy scipy yfinance scikit-learn")
    sys.exit(1)

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
NY_TZ = ZoneInfo("America/New_York")
HK_TZ = ZoneInfo("Asia/Hong_Kong")

# Exact v3 Notebook Constants (Cell 4, Cell 31, Cell 33, Cell 37)
DIVIDEND_YIELD_ASSUMPTION = 0.0
PREDICTION_HORIZON_HOURS = 24
MAX_QUOTE_AGE_HOURS = 6
PRICE_HISTORY_FIDELITY_MINUTES = 10

SET_D_FEATURES = [
    "moneyness_z_vix",
    "bs_prob_vix9d",
    "bs_prob_vix",
    "vol_term_slope_30d_3m",
    "implied_option_skew",
    "bs_prob_skew_adj",
    "market_logit",
    "return_5d",
    "abs_log_moneyness",
    "vol_term_slope_9d_30d",
]

DATA_DIR = Path(__file__).resolve().parent / "paper_trading_data"
LEDGER_PATH = DATA_DIR / "paper_trades_ledger.csv"
STATE_PATH = DATA_DIR / "portfolio_state.json"
SNAPSHOT_CACHE_PATH = DATA_DIR / "v3_historical_snapshots.csv"
MODEL_CACHE_PATH = DATA_DIR / "v3_rf_model.pkl"

LEDGER_COLUMNS = [
    "trade_id",
    "entry_time_utc",
    "entry_time_hk",
    "strategy",
    "market_id",
    "question",
    "expiry_date",
    "strike",
    "yes_token_id",
    "no_token_id",
    "side",
    "pm_yes_mid",
    "entry_price",
    "fee_buffer",
    "unit_cost",
    "p_hat_yes",
    "p_rf_yes",
    "p_vix9d_yes",
    "p_call_spread",
    "signal_edge",
    "shares",
    "capital_risked",
    "book_depth_shares",
    "status",
    "exit_reason",
    "exit_price",
    "resolved_yes",
    "realized_pnl",
    "settled_time_utc",
]

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "ISOM3360-v3-PaperTrader/2.0"})


# ---------------------------------------------------------------------------
# Helpers: Market Hours, Non-blocking Keyboard ('q' to quit), HTTP, Parsing
# ---------------------------------------------------------------------------
def is_us_market_open(now_utc=None):
    """Return True during regular US equity options hours (Mon-Fri, 09:30-16:00 ET)."""
    now_utc = now_utc or datetime.now(timezone.utc)
    now_ny = now_utc.astimezone(NY_TZ)
    if now_ny.weekday() >= 5:
        return False
    mins = now_ny.hour * 60 + now_ny.minute
    return (9 * 60 + 30) <= mins <= (16 * 60)


class NonBlockingKeyReader:
    """Allows pressing 'q' (quit), 's' (status), or 'r' (run now) without Enter."""

    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.old_settings = None

    def __enter__(self):
        if self.fd is not None:
            self.old_settings = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fd is not None and self.old_settings is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def poll_key(self, timeout=0.25):
        if self.fd is None:
            time.sleep(timeout)
            return None
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            return sys.stdin.read(1).lower()
        return None


def request_json(url, params=None, timeout=20, retries=2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = HTTP.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code is not None and 400 <= status_code < 500 and status_code != 429:
                break
            if attempt < retries:
                time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"HTTP request failed for {url}: {last_err}")


def parse_json_field(value):
    if isinstance(value, (list, dict)):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(text)
            except Exception:
                pass
    return value


def to_utc_timestamp(value):
    if value is None:
        return pd.NaT
    text = str(value).strip()
    if not text or re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return pd.NaT
    return pd.to_datetime(text, utc=True, errors="coerce")


def ensure_utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def extract_strike(question):
    if not question:
        return np.nan
    patterns = [
        r"(?:close|closes|closing|finish|finishes|settle|settles).*?(?:above|over|greater than|at least)\s*(?:US\$|\$)?\s*([\d,]+(?:\.\d+)?)",
        r"(?:above|over|greater than|at least)\s*(?:US\$|\$)?\s*([\d,]+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        m = re.search(pattern, str(question), flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass
    return np.nan


def is_spy_close_above_market(market, event=None):
    parts = [str(market.get(k, "") or "") for k in ("question", "description", "slug")]
    if event:
        parts += [str(event.get(k, "") or "") for k in ("title", "description", "slug")]
    text = " ".join(parts).lower()
    has_spy = bool(re.search(r"\bspy\b", text)) or "spdr s&p 500" in text or "s&p 500 etf" in text
    has_direction = any(t in text for t in ("above", "over", "greater than", "at least"))
    has_close = any(t in text for t in ("close", "closes", "closing", "closing price"))
    return bool(has_spy and has_direction and has_close)


def parse_yes_no_tokens(market):
    outcomes = parse_json_field(market.get("outcomes"))
    tokens = parse_json_field(market.get("clobTokenIds") or market.get("clob_token_ids"))
    yes_id, no_id = None, None
    if isinstance(outcomes, list) and isinstance(tokens, list) and len(outcomes) == len(tokens):
        for o, t in zip(outcomes, tokens):
            label = str(o).strip().lower()
            if label == "yes":
                yes_id = str(t)
            elif label == "no":
                no_id = str(t)
    elif isinstance(tokens, list) and tokens:
        yes_id = str(tokens[0])
        no_id = str(tokens[1]) if len(tokens) > 1 else None
    return yes_id, no_id


def parse_closed(market):
    val = market.get("closed")
    return val is True or str(val).strip().lower() in {"true", "1", "yes"}


def parse_resolved_yes_outcome(market):
    if not parse_closed(market):
        return np.nan
    outcomes = parse_json_field(market.get("outcomes"))
    prices = parse_json_field(market.get("outcomePrices"))
    if not (isinstance(outcomes, list) and isinstance(prices, list) and len(outcomes) == len(prices)):
        return np.nan
    mapping = {}
    for o, p in zip(outcomes, prices):
        try:
            mapping[str(o).strip().lower()] = float(p)
        except (TypeError, ValueError):
            return np.nan
    if "yes" not in mapping or "no" not in mapping:
        return np.nan
    if mapping["yes"] >= 0.999 and mapping["no"] <= 0.001:
        return 1.0
    if mapping["no"] >= 0.999 and mapping["yes"] <= 0.001:
        return 0.0
    return np.nan


def flatten_yfinance_columns(frame, ticker):
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if ticker in set(map(str, frame.columns.get_level_values(level))):
                frame = frame.xs(ticker, axis=1, level=level, drop_level=True)
                break
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [col[0] if isinstance(col, tuple) else col for col in frame.columns]
    return frame


def compute_set_d_features_row(spot, strike, T_years, rf, vix_lvl, vix9d_lvl, vix3m_lvl, skew_idx, ret_5d, pm_yes):
    """Exact Set D feature calculation matching v3 Notebook Cell 29 (DIVIDEND_YIELD_ASSUMPTION = 0.0)."""
    T = max(float(T_years), 1e-5)
    vix_dec = max(float(vix_lvl) / 100.0, 0.05) if np.isfinite(vix_lvl) else 0.16
    vix9d_dec = max(float(vix9d_lvl) / 100.0, 0.05) if np.isfinite(vix9d_lvl) else vix_dec
    vix3m_dec = max(float(vix3m_lvl) / 100.0, 0.05) if np.isfinite(vix3m_lvl) else vix_dec
    skew_val = float(skew_idx) if np.isfinite(skew_idx) else 130.0
    rf_val = float(rf) if np.isfinite(rf) else 0.04
    log_m = math.log(spot / strike)

    moneyness_z_vix = log_m / (vix_dec * math.sqrt(T))
    d2_vix = (log_m + (rf_val - DIVIDEND_YIELD_ASSUMPTION - 0.5 * vix_dec ** 2) * T) / (vix_dec * math.sqrt(T))
    d2_vix9d = (log_m + (rf_val - DIVIDEND_YIELD_ASSUMPTION - 0.5 * vix9d_dec ** 2) * T) / (vix9d_dec * math.sqrt(T))
    bs_prob_vix = float(norm.cdf(d2_vix))
    bs_prob_vix9d = float(norm.cdf(d2_vix9d))

    implied_option_skew = -(skew_val - 100.0) / 10.0
    bs_prob_skew_adj = float(
        np.clip(
            bs_prob_vix9d - (implied_option_skew / 6.0) * (d2_vix9d ** 2 - 1.0) * norm.pdf(d2_vix9d) * 0.15,
            1e-4,
            1.0 - 1e-4,
        )
    )
    vol_term_slope_9d_30d = vix9d_dec / vix_dec
    vol_term_slope_30d_3m = vix_dec / vix3m_dec
    pm_clip = float(np.clip(pm_yes, 0.005, 0.995)) if np.isfinite(pm_yes) else 0.5
    market_logit = math.log(pm_clip / (1.0 - pm_clip))

    return {
        "moneyness_z_vix": moneyness_z_vix,
        "bs_prob_vix9d": bs_prob_vix9d,
        "bs_prob_vix": bs_prob_vix,
        "vol_term_slope_30d_3m": vol_term_slope_30d_3m,
        "implied_option_skew": implied_option_skew,
        "bs_prob_skew_adj": bs_prob_skew_adj,
        "market_logit": market_logit,
        "return_5d": float(ret_5d) if np.isfinite(ret_5d) else 0.0,
        "abs_log_moneyness": abs(log_m),
        "vol_term_slope_9d_30d": vol_term_slope_9d_30d,
    }


# ---------------------------------------------------------------------------
# Exact v3 Historical Training Pipeline (Cached to paper_trading_data/v3_rf_model.pkl)
# ---------------------------------------------------------------------------
def discover_historical_resolved_spy_markets(max_search_pages=3, pause_seconds=0.10):
    raw_by_key = {}
    for query in ("SPY closes above", "SPY close above", "SPY"):
        for page in range(1, max_search_pages + 1):
            params = {"q": query, "keep_closed_markets": 1, "limit_per_type": 100, "page": page}
            try:
                payload = request_json(f"{GAMMA_BASE}/public-search", params=params)
            except Exception:
                break
            if not isinstance(payload, dict):
                break
            for m in payload.get("markets", []) or []:
                if isinstance(m, dict) and is_spy_close_above_market(m):
                    key = str(m.get("conditionId") or m.get("id") or m.get("slug"))
                    raw_by_key[key] = (m, None)
            events = payload.get("events", []) or []
            if not events and not (payload.get("markets") or []):
                break
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                full_ev = ev
                if not ev.get("markets") and ev.get("id"):
                    try:
                        d = request_json(f"{GAMMA_BASE}/events/{ev['id']}")
                        if isinstance(d, dict):
                            full_ev = d
                    except Exception:
                        pass
                for m in full_ev.get("markets", []) or []:
                    if isinstance(m, dict) and is_spy_close_above_market(m, full_ev):
                        key = str(m.get("conditionId") or m.get("condition_id") or m.get("id") or m.get("slug"))
                        raw_by_key[key] = (m, full_ev)
            time.sleep(pause_seconds)

    rows = []
    for m, ev in raw_by_key.values():
        q = m.get("question") or (ev or {}).get("title") or ""
        s_raw = next((x for x in (m.get("endDate"), m.get("endDateIso"), m.get("end_date")) if pd.notna(to_utc_timestamp(x))), None)
        s_ts = to_utc_timestamp(s_raw)
        yes_tid, _ = parse_yes_no_tokens(m)
        outcome = parse_resolved_yes_outcome(m)
        strike = extract_strike(q)
        mid = str(m.get("id") or m.get("conditionId") or "")
        if not mid or pd.isna(s_ts) or not yes_tid or pd.isna(outcome) or pd.isna(strike):
            continue
        rows.append({
            "market_id": mid,
            "settlement_datetime": s_ts,
            "strike_price": float(strike),
            "yes_token_id": yes_tid,
            "outcome_yes": float(outcome),
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset=["market_id"]).sort_values(["settlement_datetime", "strike_price"]).reset_index(drop=True)
    return df


def fetch_yes_price_at_anchor(token_id, anchor_ts):
    anchor_ts = ensure_utc(anchor_ts)
    end_ts = int(anchor_ts.timestamp())
    start_ts = int((anchor_ts - pd.Timedelta(hours=MAX_QUOTE_AGE_HOURS)).timestamp())
    params = {"market": str(token_id), "startTs": start_ts, "endTs": end_ts, "fidelity": PRICE_HISTORY_FIDELITY_MINUTES}
    try:
        payload = request_json(f"{CLOB_BASE}/prices-history", params=params, timeout=15, retries=1)
        history = payload.get("history", []) if isinstance(payload, dict) else []
    except Exception:
        return np.nan, True
    points = []
    for item in history:
        try:
            pts = pd.to_datetime(int(item["t"]), unit="s", utc=True)
            p = float(item["p"])
            if pts <= anchor_ts and 0.0 <= p <= 1.0:
                points.append((pts, p))
        except Exception:
            continue
    if not points:
        return np.nan, False
    _, price = max(points, key=lambda pair: pair[0])
    return price, False


def download_daily_series_utc(ticker, start_str, end_str):
    raw = yf.download(ticker, start=start_str, end=end_str, auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["close_ts_utc", "Close", "Adj Close"])
    raw = flatten_yfinance_columns(raw, ticker).reset_index()
    dcol = "Date" if "Date" in raw.columns else raw.columns[0]
    dates = pd.to_datetime(raw[dcol], errors="coerce").dt.date
    close_local = pd.to_datetime(dates.astype(str)).dt.tz_localize("America/New_York") + pd.Timedelta(hours=16)
    raw["close_ts_utc"] = close_local.dt.tz_convert("UTC")
    raw["Close"] = pd.to_numeric(raw["Close"], errors="coerce")
    raw["Adj Close"] = pd.to_numeric(raw.get("Adj Close", raw["Close"]), errors="coerce")
    return raw.dropna(subset=["close_ts_utc", "Close"]).sort_values("close_ts_utc").reset_index(drop=True)


def fetch_fred_dgs3mo():
    try:
        raw = pd.read_csv(FRED_CSV_URL)
        dcol = "observation_date" if "observation_date" in raw.columns else raw.columns[0]
        vcol = "DGS3MO" if "DGS3MO" in raw.columns else raw.columns[-1]
        out = raw[[dcol, vcol]].copy()
        out.columns = ["date", "rf"]
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
        out["rf"] = pd.to_numeric(out["rf"], errors="coerce") / 100.0
        return out.dropna()
    except Exception:
        return pd.DataFrame(columns=["date", "rf"])


def build_or_load_v3_rf_model(force_retrain=False, max_age_days=7):
    """Train or load the exact v3 Random Forest [Lec 6] model on Set D features."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except ImportError:
        print("ERROR: scikit-learn is required for the exact v3 Random Forest strategy.")
        print("Install it once with: pip3 install scikit-learn")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_CACHE_PATH.exists() and not force_retrain:
        age_days = (time.time() - MODEL_CACHE_PATH.stat().st_mtime) / 86400.0
        if age_days <= max_age_days:
            with open(MODEL_CACHE_PATH, "rb") as f:
                bundle = pickle.load(f)
            print(
                f"Loaded cached v3 Random Forest model ({bundle['n_rows']} contracts / "
                f"{bundle['n_dates']} dates, trained {bundle['trained_at_utc']})."
            )
            return bundle["model"]

    print("=" * 84)
    print("TRAINING EXACT v3 RANDOM FOREST MODEL (first run or refresh — cached afterwards)...")
    print("=" * 84)
    markets = discover_historical_resolved_spy_markets()
    if markets.empty:
        raise RuntimeError("Could not discover historical resolved Polymarket SPY markets for training.")
    markets["prediction_timestamp"] = markets["settlement_datetime"] - pd.Timedelta(hours=PREDICTION_HORIZON_HOURS)
    markets["observation_id"] = markets.apply(
        lambda r: f"{r['market_id']}_{r['prediction_timestamp'].strftime('%Y%m%dT%H%M%SZ')}", axis=1
    )

    if SNAPSHOT_CACHE_PATH.exists() and SNAPSHOT_CACHE_PATH.stat().st_size > 0:
        cached = pd.read_csv(SNAPSHOT_CACHE_PATH)
        done_ids = set(cached.loc[~cached.get("api_err", False).astype(bool), "observation_id"].astype(str))
    else:
        cached = pd.DataFrame()
        done_ids = set()

    pending = markets[~markets["observation_id"].isin(done_ids)].copy()
    print(f"Historical SPY contracts found: {len(markets)} | Cached: {len(done_ids)} | Fetching new: {len(pending)}")

    if not pending.empty:
        batch = []
        total = len(pending)
        for i, (_, r) in enumerate(pending.iterrows(), start=1):
            pm_p, api_err = fetch_yes_price_at_anchor(r["yes_token_id"], r["prediction_timestamp"])
            batch.append({
                "observation_id": r["observation_id"],
                "market_id": r["market_id"],
                "settlement_datetime": r["settlement_datetime"].isoformat(),
                "prediction_timestamp": r["prediction_timestamp"].isoformat(),
                "strike_price": r["strike_price"],
                "outcome_yes": r["outcome_yes"],
                "market_yes_price": pm_p,
                "api_err": api_err,
            })
            if len(batch) >= 25 or i == total:
                bdf = pd.DataFrame(batch)
                write_hdr = not SNAPSHOT_CACHE_PATH.exists() or SNAPSHOT_CACHE_PATH.stat().st_size == 0
                bdf.to_csv(SNAPSHOT_CACHE_PATH, mode="a", header=write_hdr, index=False)
                batch = []
                print(f"  Fetched historical CLOB quotes: {i}/{total}")
            time.sleep(0.06)

    snaps = pd.read_csv(SNAPSHOT_CACHE_PATH).drop_duplicates("observation_id", keep="last")
    snaps["settlement_datetime"] = pd.to_datetime(snaps["settlement_datetime"], utc=True, errors="coerce")
    snaps["prediction_timestamp"] = pd.to_datetime(snaps["prediction_timestamp"], utc=True, errors="coerce")
    snaps["market_yes_price"] = pd.to_numeric(snaps["market_yes_price"], errors="coerce")
    snaps["strike_price"] = pd.to_numeric(snaps["strike_price"], errors="coerce")
    snaps["outcome_yes"] = pd.to_numeric(snaps["outcome_yes"], errors="coerce")
    snaps = snaps.dropna(subset=["settlement_datetime", "prediction_timestamp", "market_yes_price", "strike_price", "outcome_yes"]).copy()
    snaps = snaps[snaps["market_yes_price"].between(0.0, 1.0) & snaps["outcome_yes"].isin([0.0, 1.0])].copy()
    snaps = snaps.sort_values("prediction_timestamp").reset_index(drop=True)

    min_ts = snaps["prediction_timestamp"].min()
    max_ts = snaps["prediction_timestamp"].max()
    start_str = (min_ts - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    end_str = (max_ts + pd.Timedelta(days=3)).strftime("%Y-%m-%d")

    print("Downloading SPY, ^VIX, ^VIX9D, ^VIX3M, ^SKEW, and FRED DGS3MO for Set D feature engineering...")
    spy = download_daily_series_utc("SPY", start_str, end_str)
    vix = download_daily_series_utc("^VIX", start_str, end_str)
    vix9d = download_daily_series_utc("^VIX9D", start_str, end_str)
    vix3m = download_daily_series_utc("^VIX3M", start_str, end_str)
    skew = download_daily_series_utc("^SKEW", start_str, end_str)
    fred = fetch_fred_dgs3mo()

    # Precompute 5-day SPY return on Adj Close (matching Cell 6 asof_spy_features)
    spy["ret_5d"] = spy["Adj Close"].pct_change(5)

    def asof_merge_col(df_left, df_right, src_col, dst_col):
        if df_right.empty:
            df_left[dst_col] = np.nan
            return df_left
        m = pd.merge_asof(
            df_left[["prediction_timestamp"]],
            df_right[["close_ts_utc", src_col]],
            left_on="prediction_timestamp",
            right_on="close_ts_utc",
            direction="backward",
            allow_exact_matches=False,
        )
        df_left[dst_col] = m[src_col].values
        return df_left

    snaps = asof_merge_col(snaps, spy, "Close", "spot")
    snaps = asof_merge_col(snaps, spy, "ret_5d", "return_5d")
    snaps = asof_merge_col(snaps, vix, "Close", "vix_level")
    snaps = asof_merge_col(snaps, vix9d, "Close", "vix9d_level")
    snaps = asof_merge_col(snaps, vix3m, "Close", "vix3m_level")
    snaps = asof_merge_col(snaps, skew, "Close", "skew_index")

    rf_vals = []
    for ts in snaps["prediction_timestamp"]:
        if not fred.empty:
            ld = ts.tz_convert(NY_TZ).date()
            sub = fred[fred["date"] < ld]
            rf_vals.append(float(sub["rf"].iloc[-1]) if not sub.empty else 0.04)
        else:
            rf_vals.append(0.04)
    snaps["rf"] = rf_vals

    feat_rows = []
    valid_mask = []
    for _, r in snaps.iterrows():
        if not np.isfinite(r["spot"]) or r["spot"] <= 0:
            valid_mask.append(False)
            continue
        T_y = max((r["settlement_datetime"] - r["prediction_timestamp"]).total_seconds() / (365.25 * 24 * 3600), 1e-5)
        fdict = compute_set_d_features_row(
            spot=r["spot"],
            strike=r["strike_price"],
            T_years=T_y,
            rf=r["rf"],
            vix_lvl=r["vix_level"],
            vix9d_lvl=r["vix9d_level"],
            vix3m_lvl=r["vix3m_level"],
            skew_idx=r["skew_index"],
            ret_5d=r["return_5d"],
            pm_yes=r["market_yes_price"],
        )
        feat_rows.append(fdict)
        valid_mask.append(True)

    X_train = pd.DataFrame(feat_rows)[SET_D_FEATURES]
    y_train = snaps.loc[valid_mask, "outcome_yes"].astype(int).to_numpy()
    n_dates = snaps.loc[valid_mask, "settlement_datetime"].dt.date.nunique()

    rf_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("m", RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=20, random_state=42, n_jobs=-1)),
    ])
    rf_pipe.fit(X_train, y_train)

    bundle = {
        "model": rf_pipe,
        "features": SET_D_FEATURES,
        "n_rows": len(X_train),
        "n_dates": int(n_dates),
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    with open(MODEL_CACHE_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Trained & cached v3 Random Forest on {len(X_train)} contracts across {n_dates} settlement dates.")
    return rf_pipe


# ---------------------------------------------------------------------------
# Live Data Fetchers: Polymarket Gamma + CLOB /book, Yahoo SPY + Vol Surface
# ---------------------------------------------------------------------------
def fetch_open_spy_polymarkets():
    payload = request_json(f"{GAMMA_BASE}/public-search", params={"q": "SPY closes above", "limit_per_type": 50})
    events = payload.get("events", []) if isinstance(payload, dict) else []
    rows, seen = [], set()
    for ev in events:
        for m in ev.get("markets", []):
            mid = str(m.get("id", ""))
            if not mid or mid in seen or parse_closed(m):
                continue
            if not is_spy_close_above_market(m, ev):
                continue
            strike = extract_strike(m.get("question", ""))
            end_raw = m.get("endDate") or ev.get("endDate")
            yes_tid, no_tid = parse_yes_no_tokens(m)
            if pd.isna(strike) or not end_raw or not yes_tid:
                continue
            end_utc = to_utc_timestamp(end_raw)
            if pd.isna(end_utc):
                continue
            exp_date = end_utc.tz_convert(NY_TZ).strftime("%Y-%m-%d")
            seen.add(mid)
            rows.append({
                "market_id": mid,
                "question": m.get("question", ""),
                "strike": float(strike),
                "end_utc": end_utc,
                "expiry_date": exp_date,
                "yes_token_id": yes_tid,
                "no_token_id": no_tid or "",
            })
    return pd.DataFrame(rows).sort_values(["expiry_date", "strike"]).reset_index(drop=True) if rows else pd.DataFrame()


def fetch_clob_top_of_book(token_id):
    if not token_id:
        return {"best_bid": np.nan, "bid_size": 0.0, "best_ask": np.nan, "ask_size": 0.0}
    try:
        book = request_json(f"{CLOB_BASE}/book", params={"token_id": token_id}, timeout=12, retries=1)
        bids = book.get("bids", []) if isinstance(book, dict) else []
        asks = book.get("asks", []) if isinstance(book, dict) else []
        bb = max(bids, key=lambda x: float(x["price"])) if bids else None
        ba = min(asks, key=lambda x: float(x["price"])) if asks else None
        return {
            "best_bid": float(bb["price"]) if bb else np.nan,
            "bid_size": float(bb["size"]) if bb else 0.0,
            "best_ask": float(ba["price"]) if ba else np.nan,
            "ask_size": float(ba["size"]) if ba else 0.0,
        }
    except Exception:
        return {"best_bid": np.nan, "bid_size": 0.0, "best_ask": np.nan, "ask_size": 0.0}


def fetch_live_market_snapshot():
    """Fetch live SPY spot, 5d return, ^VIX, ^VIX9D, ^VIX3M, ^SKEW, and risk-free rate."""
    spy_tk = yf.Ticker("SPY")
    intraday = spy_tk.history(period="2d", interval="1m")
    daily = spy_tk.history(period="15d", auto_adjust=False)
    spot = float(intraday["Close"].dropna().iloc[-1]) if not intraday.empty else float(daily["Close"].dropna().iloc[-1])
    adj = daily["Adj Close"].dropna() if "Adj Close" in daily.columns else daily["Close"].dropna()
    ret_5d = float(spot / float(adj.iloc[-6]) - 1.0) if len(adj) >= 6 else 0.0

    def latest_close(sym, default_val):
        try:
            h = yf.Ticker(sym).history(period="5d")
            if not h.empty:
                return float(h["Close"].dropna().iloc[-1])
        except Exception:
            pass
        return default_val

    vix_lvl = latest_close("^VIX", 16.0)
    vix9d_lvl = latest_close("^VIX9D", vix_lvl)
    vix3m_lvl = latest_close("^VIX3M", vix_lvl)
    skew_idx = latest_close("^SKEW", 130.0)
    rf = latest_close("^IRX", 4.3) / 100.0
    return {
        "spy_tk": spy_tk,
        "spot": spot,
        "ret_5d": ret_5d,
        "vix_lvl": vix_lvl,
        "vix9d_lvl": vix9d_lvl,
        "vix3m_lvl": vix3m_lvl,
        "skew_idx": skew_idx,
        "rf": rf,
    }


def compute_call_spread_digital_prob(calls_df, strike):
    if calls_df is None or calls_df.empty:
        return np.nan
    valid = calls_df[(calls_df["bid"] > 0) & (calls_df["ask"] > 0)].copy()
    if valid.empty:
        return np.nan
    valid["mid"] = 0.5 * (valid["bid"] + valid["ask"])
    valid = valid.sort_values("strike").reset_index(drop=True)
    lo = valid[valid["strike"] < strike].tail(1)
    hi = valid[valid["strike"] > strike].head(1)
    if lo.empty or hi.empty:
        return np.nan
    k_lo, c_lo = float(lo["strike"].iloc[0]), float(lo["mid"].iloc[0])
    k_hi, c_hi = float(hi["strike"].iloc[0]), float(hi["mid"].iloc[0])
    if k_hi <= k_lo:
        return np.nan
    return float(np.clip((c_lo - c_hi) / (k_hi - k_lo), 0.001, 0.999))


# ---------------------------------------------------------------------------
# Portfolio State & Ledger I/O
# ---------------------------------------------------------------------------
def load_state(default_nav=10000.0):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state = {"start_nav": default_nav, "cash_nav": default_nav, "realized_pnl": 0.0, "peak_nav": default_nav}
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def save_state(state):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_ledger():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        str_cols = ["trade_id", "entry_time_utc", "entry_time_hk", "strategy", "market_id", "question", "expiry_date", "yes_token_id", "no_token_id", "side", "status", "exit_reason", "settled_time_utc"]
        df = pd.read_csv(LEDGER_PATH, dtype={c: str for c in str_cols})
        for col in LEDGER_COLUMNS:
            if col not in df.columns:
                df[col] = "" if col in str_cols else np.nan
        for col in str_cols:
            df[col] = df[col].fillna("").astype(object)
        return df[LEDGER_COLUMNS]
    return pd.DataFrame(columns=LEDGER_COLUMNS)


def save_ledger(df):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(LEDGER_PATH, index=False)


# ---------------------------------------------------------------------------
# Core Actions: Scan, Paper-Trade, Status, Settle, Nonstop Interactive Loop
# ---------------------------------------------------------------------------
def run_live_scan(args, rf_model=None):
    mkt = fetch_live_market_snapshot()
    spy_tk = mkt["spy_tk"]
    expiries = set(spy_tk.options or [])
    markets = fetch_open_spy_polymarkets()

    now_hk = datetime.now(HK_TZ).strftime("%Y-%m-%d %H:%M:%S HKT")
    print("=" * 102)
    print(
        f"LIVE SCAN [{args.strategy.upper()}] @ {now_hk} | SPY: ${mkt['spot']:.2f} (5d {mkt['ret_5d']:+.2%}) | "
        f"VIX: {mkt['vix_lvl']:.2f} | VIX9D: {mkt['vix9d_lvl']:.2f} | SKEW: {mkt['skew_idx']:.1f}"
    )
    print("=" * 102)

    if markets.empty:
        print("No currently open SPY close-above contracts found on Polymarket.")
        return pd.DataFrame()

    chain_cache = {}
    scan_rows = []
    now_utc = pd.Timestamp.now(tz="UTC")

    for _, m in markets.iterrows():
        exp = m["expiry_date"]
        strike = m["strike"]
        if exp in expiries and exp not in chain_cache:
            try:
                chain_cache[exp] = spy_tk.option_chain(exp).calls
            except Exception:
                chain_cache[exp] = pd.DataFrame()

        yes_book = fetch_clob_top_of_book(m["yes_token_id"])
        no_book = fetch_clob_top_of_book(m["no_token_id"]) if m["no_token_id"] else {}

        yes_bid = yes_book["best_bid"]
        yes_ask = yes_book["best_ask"]
        if np.isfinite(yes_bid) and np.isfinite(yes_ask):
            pm_mid = 0.5 * (yes_bid + yes_ask)
        elif np.isfinite(yes_ask):
            pm_mid = yes_ask
        elif np.isfinite(yes_bid):
            pm_mid = yes_bid
        else:
            pm_mid = np.nan

        no_ask_direct = no_book.get("best_ask", np.nan)
        no_ask_synth = (1.0 - yes_bid) if np.isfinite(yes_bid) else np.nan
        if np.isfinite(no_ask_direct) and (not np.isfinite(no_ask_synth) or no_ask_direct <= no_ask_synth):
            no_ask = no_ask_direct
            no_ask_sz = no_book.get("ask_size", 0.0)
        else:
            no_ask = no_ask_synth
            no_ask_sz = yes_book["bid_size"]

        exp_ny_close = m["end_utc"].tz_convert(NY_TZ).replace(hour=16, minute=0, second=0, microsecond=0).tz_convert("UTC")
        hours_left = max((exp_ny_close - now_utc).total_seconds() / 3600.0, 0.25)
        T_years = hours_left / (365.25 * 24.0)

        feats = compute_set_d_features_row(
            spot=mkt["spot"],
            strike=strike,
            T_years=T_years,
            rf=mkt["rf"],
            vix_lvl=mkt["vix_lvl"],
            vix9d_lvl=mkt["vix9d_lvl"],
            vix3m_lvl=mkt["vix3m_lvl"],
            skew_idx=mkt["skew_idx"],
            ret_5d=mkt["ret_5d"],
            pm_yes=pm_mid,
        )
        p_vix9d = feats["bs_prob_vix9d"]
        p_cs = compute_call_spread_digital_prob(chain_cache.get(exp), strike)
        p_rf = float(rf_model.predict_proba(pd.DataFrame([feats])[SET_D_FEATURES])[:, 1][0]) if rf_model is not None else np.nan

        # Smart horizon routing (auto): 0DTE (<=10h) -> live SPY options; ~24h (>10h) -> leakage-free ML
        if args.strategy == "auto":
            if hours_left <= 10.0:
                p_hat = (0.5 * p_cs + 0.5 * p_vix9d) if np.isfinite(p_cs) else p_vix9d
                routed = "auto_0dte_opt"
            else:
                p_hat = p_rf if np.isfinite(p_rf) else p_vix9d
                routed = "auto_24h_ml"
        elif args.strategy == "rf":
            p_hat = p_rf
            routed = "rf"
        elif args.strategy == "vix9d":
            p_hat = p_vix9d
            routed = "vix9d"
        else:
            p_hat = p_cs if np.isfinite(p_cs) else p_vix9d
            routed = "call_spread"

        # Exact v3 Cell 37 signal rule: edge = p_hat - pm
        edge = (p_hat - pm_mid) if (np.isfinite(p_hat) and np.isfinite(pm_mid)) else np.nan

        if np.isfinite(edge) and edge > args.min_edge and np.isfinite(yes_ask) and (p_hat > yes_ask + args.fee):
            signal = "BUY_YES"
            entry_p = yes_ask
            depth = yes_book["ask_size"]
        elif np.isfinite(edge) and (-edge) > args.min_edge and np.isfinite(no_ask) and ((1.0 - p_hat) > no_ask + args.fee):
            signal = "BUY_NO"
            entry_p = no_ask
            depth = no_ask_sz
        else:
            signal = "NO_TRADE"
            entry_p = yes_ask if np.isfinite(yes_ask) else np.nan
            depth = 0.0

        scan_rows.append({
            "market_id": m["market_id"],
            "question": m["question"],
            "expiry_date": exp,
            "strike": strike,
            "yes_token_id": m["yes_token_id"],
            "no_token_id": m["no_token_id"],
            "pm_mid": round(pm_mid, 4) if np.isfinite(pm_mid) else np.nan,
            "yes_ask": round(yes_ask, 4) if np.isfinite(yes_ask) else np.nan,
            "no_ask": round(no_ask, 4) if np.isfinite(no_ask) else np.nan,
            "p_rf": round(p_rf, 4) if np.isfinite(p_rf) else np.nan,
            "p_vix9d": round(p_vix9d, 4),
            "p_cs": round(p_cs, 4) if np.isfinite(p_cs) else np.nan,
            "p_hat": round(p_hat, 4) if np.isfinite(p_hat) else np.nan,
            "edge": round(edge, 4) if np.isfinite(edge) else np.nan,
            "signal": signal,
            "entry_price": round(entry_p, 4) if np.isfinite(entry_p) else np.nan,
            "depth_sh": round(depth, 1),
        })
        time.sleep(0.06)

    df = pd.DataFrame(scan_rows)
    disp_cols = ["expiry_date", "strike", "pm_mid", "yes_ask", "p_rf", "p_vix9d", "p_hat", "edge", "signal", "depth_sh"]
    print(df[disp_cols].to_string(index=False))
    return df


def execute_paper_trades(args, rf_model=None):
    if not is_us_market_open() and not args.allow_offhours:
        now_ny = datetime.now(NY_TZ).strftime("%a %Y-%m-%d %H:%M ET")
        print(f"US Equity Options Market is CLOSED ({now_ny}). Skipping trade entry to avoid stale quotes.")
        return

    if not is_us_market_open() and args.allow_offhours:
        print("WARNING: Running with --allow-offhours while US markets are CLOSED.")

    scan_df = run_live_scan(args, rf_model=rf_model)
    if scan_df.empty:
        return

    cands = scan_df[scan_df["signal"].isin(["BUY_YES", "BUY_NO"])].copy()
    if cands.empty:
        print(f"\nNo signals cleared tau*={args.min_edge:.2%} with positive post-fee Kelly edge (fee={args.fee:.2%}).")
        return

    state = load_state(default_nav=args.nav)
    ledger = load_ledger()
    open_market_ids = set(ledger.loc[ledger["status"] == "OPEN", "market_id"].astype(str)) if not ledger.empty else set()
    cands = cands[~cands["market_id"].astype(str).isin(open_market_ids)].copy()
    if cands.empty:
        print("\nAll qualifying signals already have OPEN paper positions in ledger.")
        return

    nav = float(state["cash_nav"])
    new_rows = []
    now_utc = datetime.now(timezone.utc)
    now_utc_str = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    now_hk_str = now_utc.astimezone(HK_TZ).strftime("%Y-%m-%d %H:%M:%S")

    # Exact v3 Cell 37 Quarter-Kelly + 5% same-day correlated risk cap
    for exp_date, grp in cands.groupby("expiry_date"):
        already_risked = float(
            ledger.loc[(ledger["status"] == "OPEN") & (ledger["expiry_date"] == exp_date), "capital_risked"].sum()
        ) if not ledger.empty else 0.0
        rem_budget = max(0.0, args.max_daily_risk * nav - already_risked)
        if rem_budget < 5.0:
            print(f"Daily 5% risk cap reached for expiry {exp_date} (${already_risked:.2f} already risked).")
            continue

        raw_allocs = []
        for _, r in grp.iterrows():
            entry_p = float(r["entry_price"])
            p_win = float(r["p_hat"]) if r["signal"] == "BUY_YES" else (1.0 - float(r["p_hat"]))
            raw_kelly = max(0.0, (p_win - (entry_p + args.fee)) / max(1.0 - entry_p, 0.05))
            raw_allocs.append(args.kelly * raw_kelly)

        total_raw = sum(raw_allocs)
        scale = min(1.0, (rem_budget / nav) / total_raw) if total_raw > 0 else 0.0

        for idx_r, (_, r) in enumerate(grp.iterrows()):
            entry_p = float(r["entry_price"])
            unit_cost = entry_p + args.fee
            dollars = nav * raw_allocs[idx_r] * scale
            desired_shares = dollars / max(unit_cost, 1e-4)
            max_liq = float(r["depth_sh"]) if r["depth_sh"] > 0 else desired_shares
            shares = min(desired_shares, max_liq)
            cap_risked = shares * unit_cost
            if cap_risked < 2.0:
                continue

            tid = f"PT_{now_utc.strftime('%Y%m%d_%H%M%S')}_{r['market_id']}"
            new_rows.append({
                "trade_id": tid,
                "entry_time_utc": now_utc_str,
                "entry_time_hk": now_hk_str,
                "strategy": args.strategy,
                "market_id": str(r["market_id"]),
                "question": r["question"],
                "expiry_date": exp_date,
                "strike": r["strike"],
                "yes_token_id": r["yes_token_id"],
                "no_token_id": r["no_token_id"],
                "side": r["signal"],
                "pm_yes_mid": r["pm_mid"],
                "entry_price": round(entry_p, 4),
                "fee_buffer": args.fee,
                "unit_cost": round(unit_cost, 4),
                "p_hat_yes": r["p_hat"],
                "p_rf_yes": r["p_rf"],
                "p_vix9d_yes": r["p_vix9d"],
                "p_call_spread": r["p_cs"],
                "signal_edge": r["edge"],
                "shares": round(shares, 2),
                "capital_risked": round(cap_risked, 2),
                "book_depth_shares": r["depth_sh"],
                "status": "OPEN",
                "resolved_yes": np.nan,
                "realized_pnl": np.nan,
                "settled_time_utc": "",
            })

    if new_rows:
        added_df = pd.DataFrame(new_rows)
        ledger = pd.concat([ledger, added_df], ignore_index=True) if not ledger.empty else added_df
        save_ledger(ledger)
        print(f"\nLogged {len(new_rows)} NEW simulated paper trade(s) to {LEDGER_PATH}:")
        print(added_df[["trade_id", "expiry_date", "strike", "side", "unit_cost", "p_hat_yes", "signal_edge", "shares", "capital_risked"]].to_string(index=False))
    else:
        print("\nNo new paper trades entered.")


def evaluate_early_take_profit(
    p_win,
    live_bid,
    unit_cost,
    exit_fee=0.01,
    hours_left=6.0,
    z_score=1.0,
    skew_idx=130.0,
    side="BUY_YES",
    pos_weight=0.02,
    risk_aversion=0.25,
):
    """
    Statistical Early Take-Profit Evaluator (Certainty Equivalent vs. Immediate Exit):
      Compares risk-free early exit value v_exit = live_bid - exit_fee against the
      variance-, negative-skewness-, kurtosis-, crash-tail-, and pin-gamma-adjusted
      Certainty Equivalent (CE) of holding to expiry.
    """
    p = float(np.clip(p_win, 1e-4, 1.0 - 1e-4))
    v_exit = float(live_bid) - float(exit_fee)
    ev_hold = p
    var_hold = p * (1.0 - p)
    std_hold = math.sqrt(var_hold)
    skew_hold = (1.0 - 2.0 * p) / max(std_hold, 1e-6)
    kurt_hold = (1.0 - 6.0 * var_hold) / max(var_hold, 1e-4)

    var_pen = 0.5 * risk_aversion * max(pos_weight / 0.05, 0.25) * var_hold
    neg_skew_pen = 0.015 * max(0.0, -skew_hold) * (1.0 - p)
    kurt_pen = 0.002 * min(max(0.0, kurt_hold), 15.0) * (1.0 - p)
    mkt_tail_pen = (0.012 * max(0.0, (float(skew_idx) - 125.0) / 25.0) * (1.0 - p)) if side == "BUY_YES" else 0.0
    pin_gamma_pen = 0.020 * math.exp(-0.5 * (float(z_score) ** 2)) * min(1.0, 4.0 / max(float(hours_left), 0.5))
    opp_pen = 0.005 * min(1.0, max(float(hours_left), 0.0) / 24.0)

    total_pen = var_pen + neg_skew_pen + kurt_pen + mkt_tail_pen + pin_gamma_pen + opp_pen
    ce_hold = max(0.0, ev_hold - total_pen)
    should_exit = (v_exit > float(unit_cost)) and (v_exit > ce_hold)
    return {
        "should_exit": bool(should_exit),
        "v_exit": round(v_exit, 4),
        "ev_hold": round(ev_hold, 4),
        "ce_hold": round(ce_hold, 4),
        "skew_hold": round(skew_hold, 3),
        "kurt_hold": round(kurt_hold, 3),
        "total_pen": round(total_pen, 4),
        "edge_take_profit": round(v_exit - ce_hold, 4),
    }


def check_and_execute_early_exits(args, rf_model=None):
    """Evaluate all OPEN paper positions for statistical early take-profit vs. holding."""
    if getattr(args, "no_early_exit", False):
        return
    ledger = load_ledger()
    state = load_state(default_nav=args.nav)
    open_df = ledger[ledger["status"] == "OPEN"]
    if open_df.empty:
        return

    mkt = fetch_live_market_snapshot()
    spy_tk = mkt["spy_tk"]
    expiries = set(spy_tk.options or [])
    chain_cache = {}
    now_utc = pd.Timestamp.now(tz="UTC")
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    nav = float(state["cash_nav"])
    exited = 0

    print("\n--- STATISTICAL EARLY TAKE-PROFIT CHECK (Exit EV vs. Skew/Tail-Adjusted Hold CE) ---")
    for idx, row in open_df.iterrows():
        side = str(row["side"])
        exp = str(row["expiry_date"])
        strike = float(row["strike"])
        unit_cost = float(row["unit_cost"])
        shares = float(row["shares"])
        yes_tid = str(row["yes_token_id"])
        no_tid = str(row["no_token_id"])

        yes_book = fetch_clob_top_of_book(yes_tid)
        no_book = fetch_clob_top_of_book(no_tid) if no_tid else {}
        if side == "BUY_YES":
            live_bid = yes_book["best_bid"]
            bid_sz = yes_book["bid_size"]
        else:
            no_bid_dir = no_book.get("best_bid", np.nan)
            no_bid_syn = (1.0 - yes_book["best_ask"]) if np.isfinite(yes_book["best_ask"]) else np.nan
            if np.isfinite(no_bid_dir) and (not np.isfinite(no_bid_syn) or no_bid_dir >= no_bid_syn):
                live_bid = no_bid_dir
                bid_sz = no_book.get("bid_size", 0.0)
            else:
                live_bid = no_bid_syn
                bid_sz = yes_book["ask_size"]

        if not np.isfinite(live_bid) or live_bid <= 0:
            continue

        exp_close_utc = (pd.Timestamp(exp).tz_localize(NY_TZ) + pd.Timedelta(hours=16)).tz_convert("UTC")
        hours_left = max((exp_close_utc - now_utc).total_seconds() / 3600.0, 0.25)
        T_years = hours_left / (365.25 * 24.0)
        pm_mid = 0.5 * (yes_book["best_bid"] + yes_book["best_ask"]) if (np.isfinite(yes_book["best_bid"]) and np.isfinite(yes_book["best_ask"])) else live_bid
        feats = compute_set_d_features_row(
            spot=mkt["spot"], strike=strike, T_years=T_years, rf=mkt["rf"],
            vix_lvl=mkt["vix_lvl"], vix9d_lvl=mkt["vix9d_lvl"], vix3m_lvl=mkt["vix3m_lvl"],
            skew_idx=mkt["skew_idx"], ret_5d=mkt["ret_5d"], pm_yes=pm_mid,
        )
        p_v9 = feats["bs_prob_vix9d"]
        if exp in expiries and exp not in chain_cache:
            try:
                chain_cache[exp] = spy_tk.option_chain(exp).calls
            except Exception:
                chain_cache[exp] = pd.DataFrame()
        p_cs = compute_call_spread_digital_prob(chain_cache.get(exp), strike)
        if hours_left <= 10.0 or rf_model is None:
            p_yes = (0.5 * p_cs + 0.5 * p_v9) if np.isfinite(p_cs) else p_v9
        else:
            p_yes = float(rf_model.predict_proba(pd.DataFrame([feats])[SET_D_FEATURES])[:, 1][0])

        p_win = p_yes if side == "BUY_YES" else (1.0 - p_yes)
        pos_weight = (shares * live_bid) / max(nav, 1.0)
        ev = evaluate_early_take_profit(
            p_win=p_win, live_bid=live_bid, unit_cost=unit_cost, exit_fee=args.fee,
            hours_left=hours_left, z_score=feats["moneyness_z_vix"], skew_idx=mkt["skew_idx"],
            side=side, pos_weight=pos_weight, risk_aversion=args.risk_aversion,
        )
        action = "TAKE_PROFIT" if (ev["should_exit"] and bid_sz > 0) else "HOLD"
        print(
            f"  {exp} ${strike:.0f} {side:7s} | cost={unit_cost:.2f} bid={live_bid:.2f} v_exit={ev['v_exit']:.3f} | "
            f"EV_hold={ev['ev_hold']:.3f} CE_hold={ev['ce_hold']:.3f} (skew={ev['skew_hold']:+.2f}, pen=-{ev['total_pen']:.3f}) -> {action}"
        )
        if action == "TAKE_PROFIT":
            pnl = shares * (ev["v_exit"] - unit_cost)
            ledger.at[idx, "status"] = "CLOSED_TP"
            ledger.at[idx, "exit_reason"] = "EARLY_TAKE_PROFIT"
            ledger.at[idx, "exit_price"] = round(float(live_bid), 4)
            ledger.at[idx, "realized_pnl"] = round(pnl, 2)
            ledger.at[idx, "settled_time_utc"] = now_str
            state["cash_nav"] = round(float(state["cash_nav"]) + pnl, 2)
            state["realized_pnl"] = round(float(state["realized_pnl"]) + pnl, 2)
            state["peak_nav"] = max(float(state["peak_nav"]), float(state["cash_nav"]))
            exited += 1

    if exited > 0:
        save_ledger(ledger)
        save_state(state)
        print(f"Executed {exited} statistical EARLY TAKE-PROFIT exit(s)!")


def settle_paper_trades(quiet_if_none=False):
    ledger = load_ledger()
    state = load_state()
    if ledger.empty or (ledger["status"] == "OPEN").sum() == 0:
        if not quiet_if_none:
            print("No OPEN paper trades to settle.")
            print_performance_summary(ledger, state)
        return

    settled_count = 0
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for idx, row in ledger[ledger["status"] == "OPEN"].iterrows():
        mid = str(row["market_id"])
        try:
            m = request_json(f"{GAMMA_BASE}/markets/{mid}", timeout=15, retries=1)
        except Exception:
            continue
        if not isinstance(m, dict):
            continue
        resolved_yes = parse_resolved_yes_outcome(m)
        if pd.isna(resolved_yes):
            continue

        resolved_int = int(resolved_yes)
        win = (resolved_int == 1 and row["side"] == "BUY_YES") or (resolved_int == 0 and row["side"] == "BUY_NO")
        shares = float(row["shares"])
        unit_cost = float(row["unit_cost"])
        pnl = shares * ((1.0 - unit_cost) if win else (-unit_cost))

        ledger.at[idx, "status"] = "CLOSED"
        ledger.at[idx, "exit_reason"] = "SETTLEMENT"
        ledger.at[idx, "exit_price"] = 1.0 if win else 0.0
        ledger.at[idx, "resolved_yes"] = resolved_int
        ledger.at[idx, "realized_pnl"] = round(pnl, 2)
        ledger.at[idx, "settled_time_utc"] = now_str
        state["cash_nav"] = round(float(state["cash_nav"]) + pnl, 2)
        state["realized_pnl"] = round(float(state["realized_pnl"]) + pnl, 2)
        state["peak_nav"] = max(float(state["peak_nav"]), float(state["cash_nav"]))
        settled_count += 1

    save_ledger(ledger)
    save_state(state)
    if settled_count > 0 or not quiet_if_none:
        print(f"Settled {settled_count} resolved trade(s).")
        print_performance_summary(ledger, state)


def print_performance_summary(ledger, state):
    print("\n" + "=" * 78)
    print("LIVE PAPER-TRADING PORTFOLIO TEAR SHEET (ISOM3360 v4.1 Strategy)")
    print("=" * 78)
    start_nav = float(state["start_nav"])
    curr_nav = float(state["cash_nav"])
    roi_pct = (curr_nav / start_nav - 1.0) * 100.0
    print(f"Starting NAV  : ${start_nav:,.2f}")
    print(f"Current NAV   : ${curr_nav:,.2f}  (Realized ROI: {roi_pct:+.2f}%)")
    if ledger.empty:
        print("Total Trades  : 0")
        return

    open_df = ledger[ledger["status"] == "OPEN"]
    closed_df = ledger[ledger["status"].isin(["CLOSED", "CLOSED_TP"])]
    tp_df = ledger[ledger["status"] == "CLOSED_TP"]
    print(f"Open Trades   : {len(open_df)}  (Capital at Risk: ${open_df['capital_risked'].sum():,.2f})")
    print(f"Closed Trades : {len(closed_df)}  (Early Take-Profits: {len(tp_df)})")

    if not closed_df.empty:
        pnls = pd.to_numeric(closed_df["realized_pnl"], errors="coerce").dropna()
        win_rate = (pnls > 0).mean() * 100.0
        gross_win = pnls[pnls > 0].sum()
        gross_loss = -pnls[pnls < 0].sum()
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
        print(f"Win Rate      : {win_rate:.2f}%")
        print(f"Profit Factor : {pf:.2f}")
        print(f"Realized P&L  : ${pnls.sum():+,.2f}")

    if not open_df.empty:
        print("\nCurrent Open Paper Positions:")
        cols = [c for c in ["trade_id", "expiry_date", "strike", "side", "unit_cost", "p_hat_yes", "signal_edge", "shares", "capital_risked"] if c in open_df.columns]
        print(open_df[cols].to_string(index=False))


def run_nonstop_loop(args, rf_model=None):
    print("=" * 84)
    print(f"NONSTOP ISOM3360 v3 PAPER TRADER STARTED  |  Strategy: {args.strategy.upper()}")
    print(f"  - Params  : tau*={args.min_edge:.2%} | fee={args.fee:.2%} | Quarter-Kelly={args.kelly}x | Daily Cap={args.max_daily_risk:.0%}")
    print(f"  - Schedule: Auto-trades every {args.interval}s when US markets OPEN (09:30-16:00 ET Mon-Fri)")
    print("  - Controls: Press [q] to QUIT | [s] for P&L STATUS | [r] to SCAN NOW")
    print("=" * 84)

    last_run_ts = 0.0
    last_standby_msg_ts = 0.0
    force_scan_now = False

    with NonBlockingKeyReader() as kb:
        while True:
            try:
                now_ts = time.time()
                market_open = is_us_market_open() or args.allow_offhours

                if force_scan_now or (market_open and (now_ts - last_run_ts >= args.interval)):
                    force_scan_now = False
                    last_run_ts = now_ts
                    if market_open:
                        check_and_execute_early_exits(args, rf_model=rf_model)
                        execute_paper_trades(args, rf_model=rf_model)
                    else:
                        print("\n[Manual Scan - US Markets Closed; option quotes may be stale]")
                        run_live_scan(args, rf_model=rf_model)
                    settle_paper_trades(quiet_if_none=True)
                    print(f"\n[Next check in {args.interval}s | Press 'q' to quit, 's' for status, 'r' to scan now]")
                elif not market_open and (now_ts - last_standby_msg_ts >= 60.0):
                    settle_paper_trades(quiet_if_none=True)
                    now_ny = datetime.now(NY_TZ).strftime("%a %H:%M ET")
                    now_hk = datetime.now(HK_TZ).strftime("%H:%M HKT")
                    print(f"[Standby {now_hk} / {now_ny}] US markets closed — waiting for 09:30 ET open... (press 'q' to quit, 's' for status, 'r' to scan)")
                    last_standby_msg_ts = now_ts

                key = kb.poll_key(timeout=0.25)
                if key == "q":
                    print("\n'q' pressed — exiting paper trader cleanly. Goodbye!")
                    break
                elif key == "s":
                    print_performance_summary(load_ledger(), load_state(default_nav=args.nav))
                elif key == "r":
                    force_scan_now = True
            except KeyboardInterrupt:
                print("\nStopped by Ctrl+C. Goodbye!")
                break
            except Exception as exc:
                print(f"\nLoop error (will retry automatically): {exc}")
                last_run_ts = time.time()


def main():
    parser = argparse.ArgumentParser(description="ISOM3360 v4.1 Leakage-Free Live Paper-Trading Simulator")
    parser.add_argument("--mode", choices=["loop", "scan", "trade", "auto", "status", "settle"], default="loop", help="Execution mode (default: loop)")
    parser.add_argument("--strategy", choices=["auto", "rf", "vix9d", "call_spread"], default="auto", help="auto (default: 0DTE->SPY options, 24h->ML), rf, vix9d, or call_spread")
    parser.add_argument("--nav", type=float, default=10000.0, help="Starting paper portfolio NAV in USD (default: 10000)")
    parser.add_argument("--min-edge", type=float, default=0.07, help="v4.1 risk-adjusted inner-CV edge threshold tau* (default: 0.07 = 7%%)")
    parser.add_argument("--fee", type=float, default=0.01, help="v4.1 cost_per_share friction buffer (default: 0.01 = 1%%)")
    parser.add_argument("--kelly", type=float, default=0.25, help="Quarter-Kelly fraction (default: 0.25)")
    parser.add_argument("--max-daily-risk", type=float, default=0.05, help="Max fraction of NAV risked per expiry date (default: 0.05 = 5%%)")
    parser.add_argument("--risk-aversion", type=float, default=0.25, help="Variance aversion coefficient for early take-profit CE (default: 0.25)")
    parser.add_argument("--no-early-exit", action="store_true", help="Disable statistical early take-profit and hold all trades to settlement")
    parser.add_argument("--interval", type=int, default=300, help="Loop polling interval in seconds (default: 300)")
    parser.add_argument("--retrain", action="store_true", help="Force re-downloading/retraining the cached ML model")
    parser.add_argument("--allow-offhours", action="store_true", help="Allow trading outside regular US market hours")
    args = parser.parse_args()

    rf_model = None
    if args.mode in ("loop", "scan", "trade", "auto") and args.strategy in ("auto", "rf"):
        rf_model = build_or_load_v3_rf_model(force_retrain=args.retrain)

    if args.mode == "loop":
        run_nonstop_loop(args, rf_model=rf_model)
    elif args.mode == "scan":
        if not is_us_market_open():
            print("NOTE: US equity options market is currently CLOSED; SPY option bids/asks may be stale.\n")
        run_live_scan(args, rf_model=rf_model)
    elif args.mode == "trade":
        check_and_execute_early_exits(args, rf_model=rf_model)
        execute_paper_trades(args, rf_model=rf_model)
    elif args.mode == "auto":
        if is_us_market_open():
            check_and_execute_early_exits(args, rf_model=rf_model)
            execute_paper_trades(args, rf_model=rf_model)
            settle_paper_trades(quiet_if_none=True)
        else:
            settle_paper_trades(quiet_if_none=True)
    elif args.mode == "settle":
        settle_paper_trades()
    elif args.mode == "status":
        print_performance_summary(load_ledger(), load_state(default_nav=args.nav))


if __name__ == "__main__":
    main()
