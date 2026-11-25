import tempfile, unittest
from pathlib import Path
import pandas as pd
import numpy as np
from engine import normalize, features, demo_dataset, purged_split, expanding_folds, replay, metrics, backtest, Config
from forward import PaperLedger

class ResearchTest(unittest.TestCase):
    def test_future_quote_and_feature_rejected(self):
        d=demo_dataset(n_dates=2);d.loc[0,'market_price_timestamp']=d.loc[0,'prediction_timestamp']+pd.Timedelta(seconds=1)
        d.loc[1,'feature_asof_timestamp']=d.loc[1,'prediction_timestamp']+pd.Timedelta(seconds=1)
        self.assertEqual(len(normalize(d)),len(d)-2)
    def test_no_invented_labels(self):
        with self.assertRaises(ValueError):normalize(demo_dataset(n_dates=2).drop(columns='label_available_timestamp'))
    def test_purged_splits(self):
        d=features(normalize(demo_dataset()));tr,te,_=purged_split(d)
        self.assertLess(tr.label_available_timestamp.max(),te.prediction_timestamp.min())
        for a,b in expanding_folds(tr):
            self.assertLess(a.label_available_timestamp.max(),b.prediction_timestamp.min());self.assertFalse(set(a.settlement_date)&set(b.settlement_date))
    def test_cash_and_replay(self):
        d=features(normalize(demo_dataset(n_dates=8)));t,e=replay(d,np.full(len(d),.99))
        self.assertTrue((e.cash>=-1e-6).all());self.assertTrue((e.locked/e.equity<=.05+1e-8).all())
        self.assertAlmostEqual(e.equity.iloc[-1],10000+t.pnl.sum(),places=6)
        self.assertTrue((t.resolved_at>=t.opened_at).all());stats,_=metrics(t,e);self.assertGreaterEqual(stats['realized_mdd_pct'],0)
    def test_demo_smoke(self):
        r=backtest(demo_dataset()); self.assertEqual(len(r['results']),5);self.assertIn(r['model_name'],r['results'])
    def test_stale_forward_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            led=PaperLedger(Path(tmp)/'ledger.json');r=backtest(demo_dataset());
            with self.assertRaises(ValueError):led.capture(demo_dataset(n_dates=1),r['model'],'demo',pd.Timestamp.now(tz='UTC'),columns=r['columns'])

if __name__=='__main__':unittest.main()
