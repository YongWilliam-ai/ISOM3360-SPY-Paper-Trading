"""Local browser UI. No outbound requests or authentication credentials."""
import argparse, hashlib, io, json, math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
import pandas as pd
from engine import backtest, cached_price_replay, demo_dataset
from forward import PaperLedger, now_utc

ROOT=Path(__file__).resolve().parent
STATE=ROOT/'.paperlab'
SESSION={}
ledger=PaperLedger(STATE/'ledger.json')

def safe(x):
    if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe(v) for v in x]
    if isinstance(x,(pd.Timestamp,)):return str(x)
    if isinstance(x,np.generic):return safe(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def result_view(out):
    trades,events,daily=out['primary']
    return safe({k:out[k] for k in ['model_name','cv','cutoff','results','cost_sensitivity','quality','columns']} | {
        'train_rows':len(out['train']),'train_dates':out['train'].settlement_date.nunique(),
        'test_rows':len(out['test']),'test_dates':out['test'].settlement_date.nunique(),
        'daily':daily.to_dict('records'),'trades':trades.to_dict('records')})

class Handler(BaseHTTPRequestHandler):
    def send_json(self,obj,status=200):
        data=json.dumps(safe(obj),allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path=='/':
            data=(ROOT/'dashboard.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        elif self.path=='/api/ledger':self.send_json(ledger.summary())
        else:self.send_error(404)
    def do_POST(self):
        # Bind localhost; reject cross-origin browser requests and unbounded bodies.
        try:
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
                return self.send_json({'error':'Cross-origin request blocked'},403)
            if not self.headers.get('Content-Type','').startswith('application/json'):raise ValueError('Expected JSON')
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<20_000_000:raise ValueError('File too large or empty (limit 20 MB)')
            req=json.loads(self.rfile.read(size)); mode=req.get('mode','strict')
            if self.path=='/api/replay':
                if mode=='demo':out=backtest(demo_dataset());out['quality']='SYNTHETIC DEMO — NOT MARKET DATA'
                else:
                    csv=req.get('csv','');frame=pd.read_csv(io.StringIO(csv),dtype={'market_id':str})
                    out=cached_price_replay(frame) if mode=='cache' else backtest(frame,legacy=mode=='legacy')
                    if mode=='strict' and out['train'].label_available_timestamp.max()<now_utc():
                        # Freeze this local session's OOS model. No automatic retraining.
                        mid=hashlib.sha256(csv.encode()+out['model_name'].encode()).hexdigest()[:16]
                        SESSION.update(model=out['model'],model_id=mid,trained_at=now_utc(),columns=out['columns'])
                self.send_json(result_view(out))
            elif self.path=='/api/capture':
                if not SESSION:raise ValueError('Upload strict timestamped historical data and run replay first. Demo/cache models cannot paper trade.')
                frame=pd.read_csv(io.StringIO(req['csv']),dtype={'market_id':str})
                self.send_json(ledger.capture(frame,**SESSION))
            elif self.path=='/api/settle':
                self.send_json(ledger.settle(pd.read_csv(io.StringIO(req['csv']),dtype={'market_id':str})))
            else:self.send_error(404)
        except Exception as exc:self.send_json({'error':str(exc)},400)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8765);args=parser.parse_args()
    server=HTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Paper Lab dashboard: http://127.0.0.1:{args.port} (local-only)');server.serve_forever()
