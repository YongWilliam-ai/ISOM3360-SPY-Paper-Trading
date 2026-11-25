"""Single, user-triggered read-only Polymarket snapshot for a reviewed contract.

Usage: python collect_book.py --slug MARKET_SLUG --features finance_row.csv --output snapshot.csv
The one-row features CSV must include reviewed settlement_datetime, strike_price,
feature_asof_timestamp, SPY/vol/return/rate fields as specified in README. No credentials.
"""
import argparse, json, re
from urllib.request import urlopen, Request
from urllib.parse import urlencode, quote
from pathlib import Path
import pandas as pd

def get_json(url):
    with urlopen(Request(url,headers={'User-Agent':'ISOM3360-PaperLab/4.0 research'}),timeout=15) as response:
        return json.load(response)

def arr(x):return json.loads(x) if isinstance(x,str) else x

def timestamp(x):
    if str(x).isdigit():return pd.to_datetime(int(x),unit='ms' if len(str(x))>=13 else 's',utc=True)
    return pd.to_datetime(x,utc=True)

def get_book(token,condition):
    b=get_json('https://clob.polymarket.com/book?'+urlencode({'token_id':token}))
    if str(b['asset_id'])!=str(token) or str(b['market']).lower()!=str(condition).lower():raise ValueError('Book/token identity mismatch')
    t=timestamp(b['timestamp']); bids=b['bids']; asks=b['asks']
    if not bids or not asks:raise ValueError('Missing two-sided order book')
    bid=max(float(x['price']) for x in bids);ask=min(float(x['price']) for x in asks)
    if not 0<bid<=ask<1:raise ValueError('Invalid or crossed book')
    depth=sum(float(x['size']) for x in asks if float(x['price'])==ask)
    if depth<=0:raise ValueError('No displayed ask depth')
    return t,bid,ask,depth

def collect(slug,finance):
    if not re.fullmatch(r'[A-Za-z0-9-]+',slug):raise ValueError('Expected exact market slug, no URL')
    if len(finance)!=1:raise ValueError('Provide exactly one reviewed feature row')
    r=finance.iloc[0].to_dict(); m=get_json('https://gamma-api.polymarket.com/markets/slug/'+quote(slug,safe=''))
    if m.get('closed') or not m.get('active'):raise ValueError('Market is not open')
    q=str(m.get('question','')); strike=re.search(r'(?:above|over|greater than)\s*\$?([\d,.]+)',q,re.I)
    if not re.search(r'\bSPY\b',q,re.I) or not re.search('clos',q,re.I) or not strike or float(strike.group(1).replace(',',''))!=float(r['strike_price']):
        raise ValueError('Market question/strike not matched. Review the exact resolution rule.')
    if str(r.get('rule_verified','')).lower() not in ('true','1'):raise ValueError('Manually verify the exact resolution rule, close timestamp and source first.')
    tokens=dict(zip([str(x).lower() for x in arr(m['outcomes'])],arr(m['clobTokenIds'])))
    y=get_book(tokens['yes'],m['conditionId']);n=get_book(tokens['no'],m['conditionId'])
    now=pd.Timestamp.now(tz='UTC');settlement=pd.to_datetime(r['settlement_datetime'],utc=True)
    if not pd.Timedelta(hours=23)<=settlement-now<=pd.Timedelta(hours=25):raise ValueError('Outside trained 24h +/-1h horizon')
    if not all(pd.Timedelta(0)<=now-x[0]<=pd.Timedelta(minutes=2) for x in (y,n)):raise ValueError('Stale/future book timestamp')
    if abs(y[0]-n[0])>pd.Timedelta(seconds=30):raise ValueError('Books not sufficiently synchronized')
    if pd.to_datetime(r['feature_asof_timestamp'],utc=True)>now:raise ValueError('Future features')
    return pd.DataFrame([{**r,'market_id':str(m['id']),'prediction_timestamp':now,'market_price_timestamp':min(y[0],n[0]),
                         'market_yes_price':(y[1]+y[2])/2,'yes_ask':y[2],'yes_ask_size':y[3],
                         'no_ask':n[2],'no_ask_size':n[3],'question':q,'market_slug':slug}])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--slug',required=True);p.add_argument('--features',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    if Path(a.output).exists():raise SystemExit('Output already exists; choose a new file to preserve evidence.')
    data=collect(a.slug,pd.read_csv(a.features));data.to_csv(a.output,index=False);print(f'Saved read-only snapshot: {a.output}')
