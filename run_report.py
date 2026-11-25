"""Create a reproducible local JSON tear sheet; no network required."""
import argparse,json
from pathlib import Path
import pandas as pd
from app import result_view
from engine import backtest,cached_price_replay,demo_dataset

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cache','legacy','strict','demo'],required=True);p.add_argument('--csv');p.add_argument('--output',required=True);a=p.parse_args()
    if a.mode=='demo':r=backtest(demo_dataset());r['quality']='SYNTHETIC DEMO — NOT MARKET DATA'
    else:
        if not a.csv:raise SystemExit('--csv is required except in demo mode')
        d=pd.read_csv(a.csv,dtype={'market_id':str});r=cached_price_replay(d) if a.mode=='cache' else backtest(d,legacy=a.mode=='legacy')
    o=result_view(r);path=Path(a.output)
    if path.exists():raise SystemExit('Choose a new output filename to preserve results.')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(o,indent=2,allow_nan=False));print(f'Wrote {path}')
