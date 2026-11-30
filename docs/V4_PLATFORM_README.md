# ISOM3360 SPY / Polymarket Paper Lab — v4

**Research and simulated cash only.** No wallets, credentials, exchange order APIs, or real funds. This is a local-first browser platform, not a hosted continuous trading service. It separates the original reported v3 numbers from a new provisional cache test and timestamp-gated prospective experiments.

## Final project submission (30 November 2026)

[**Final report and supplementary research materials**](https://github.com/YongWilliam-ai/ISOM3360-SPY-Paper-Trading/tree/main/submission_20261130): PDF, editable Word, the final Group 25 appendix workbook, clean and QA-only CSVs, v3/v4.1 notebooks, reported backtests, archived RF artifact, source and separate paper-trading snapshots. [Download the offline supplementary ZIP](./submission_20261130/ISOM3360_Supplementary_Materials.zip). The final v4.1 research model is the reported CV-selected L1; the paper trades are earlier-model pilots. See the submission README for limitations and reproduction status.

## Separate prototype interface (not part of the submitted backtests)

[**Open the public Backtest Lab →**](https://isom3360-spy-backtest-lab.artisticheart4.chatgpt.site/)

This optional independent interface was not used to generate the Group 25 report's backtest figures. No Python installation is required. The initial view is a labelled synthetic demo. Click **Run historical CSV** and select `reference/v3_historical_snapshots.csv` (GitHub or the handoff ZIP) to reproduce the provisional price-only replay. You can also import `reference/cache_replay_report.json` for the exact Python result. Files are processed within your browser; the publicly hosted site does not bundle the group dataset. This is not a live RF or real trading service.

Web source: [`public_web/`](./public_web) (static files only; Vercel configuration included).

## Start the platform

```bash
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8765. Select the synthetic demo to test the interface, or use `reference/v3_historical_snapshots.csv` in **Bundle snapshot cache** mode. Live paper mode is manually refreshed, not a scheduling or order-routing service. Stop the app with Ctrl+C. Local ledger data stay in `.paperlab/` (ignored by Git).

## Read the results correctly

* **Reported v3:** Random Forest RF: +13.11% portfolio ROI, Sharpe 4.36, MDD 4.04%, 443 trades, Brier 0.07990. VIX9D digital benchmark +19.76%, Sharpe 6.06, MDD 3.98%, Brier 0.07548. The outer test selected the top ML model; these are exploratory, optimistic price-proxy figures, not independently validated results. See `AUDIT.md`.
* **Bundle cache:** real historical source rows supplied by the project, but without the per-row feature vectors or archived quote timestamps. `cache` mode runs a price-only logistic recalibrator with a purged chronological split. It does NOT recreate the original RF. `reference/cache_replay_report.json` is the reproducible result; timestamp/price/settlement assumptions remain provisional.
* **Synthetic demo:** generated data, solely to verify code/UI. Never cite as financial performance.
* **Full CSV legacy:** uses a fixed v3-derived feature set or exact Set D definitions if VIX9D/VIX3M/SKEW levels exist; assumes a 48-hour label delay when exact arrival is absent. Proxy prices and these assumptions are not verified against historical order books.
* **Strict timestamped full CSV:** explicitly records quote timestamp, feature availability, and verified label availability; selects RF or ridge logistic via purged expanding training folds, freezes the model before test, and simulates using direct side-specific ask/size only. No historical proxy fills. A strict replay model can be used for prospective paper mode. Column timestamps are operator assertions and need source evidence. v3 Set D was discovered from the old training sample; a fresh prospective sample is needed for an independent claim.

## Export the complete historic rows and collect evidence

In your v3 notebook, after Section 8 (before the model is fitted):

```python
feat_data.to_csv('/content/v3_features_full.csv', index=False)
from google.colab import files
files.download('/content/v3_features_full.csv')
```

Upload that file in legacy mode for a provisional check. It retains the raw daily financial inputs and engineered options proxies, unlike the bundle's eight-column cache. To make a strict file, **do not invent timestamps**. Rebuild source joins using archived availability timestamps (including provider latency, holidays/early closes and vintage data), preserve selected CLOB observation times, and add independently documented resolution-observation times. Validate each market's actual rules, ticker, strict inequality and settlement source.

Required historical columns:

| Field | Definition |
|---|---|
| `market_id` | Actual unique contract ID |
| `prediction_timestamp`, `settlement_datetime` | ISO UTC, 24 hours ±1 hour apart |
| `market_price_timestamp` | Observed historical CLOB quote time, never after prediction |
| `feature_asof_timestamp` | Latest availability time of all financial inputs (strict) |
| `label_available_timestamp`, `outcome_yes` | Observed verified outcome time, ≥ settlement; 0 or 1 |
| `market_yes_price`, `strike_price`, `spy_price_at_prediction` | As-of price and strike |
| `realized_vol_20d`, `vix_level`, `treasury_3m_rate` | Decimal realized vol/rate; VIX index points |
| `return_1d`, `return_5d`, `return_20d` | Trailing decimal returns |
| `vix9d_level`, `vix3m_level`, `skew_index` | Optional v3 Set D surface inputs (index points); all three for Set D |
| `yes_ask`, `no_ask`, `yes_ask_size`, `no_ask_size` | Timestamped direct side-specific displayed best asks/depth; needed for strict historical fills |

Strict mode imposes 24h ±1h horizon, market quote ≤6h historical, no future timestamp, positive SPY/vol, and binary labels. Strict zero trades can mean missing book evidence, not zero opportunity. No extrapolation to intraday/0DTE predictions. The VIX9D proxy is not a true SPY digital replication or a risk-free arbitrage.

## Prospective simulation workflow

1. Run **Strict timestamped full CSV** to freeze a local model. The server keeps the fitted model in memory; after a restart the same CSV must be submitted again. The ledger refuses a different model ID in an existing ledger. Never load third-party pickle files.
2. Supply a fresh, operator-reviewed one-row CSV containing financial columns listed above, forecast timestamp and market price timestamp, settlement/strike and the direct YES and NO books. Keep source times and resolution rule evidence; actual quote collection must be within the 24h model horizon.
3. Optionally run the one-shot **read-only** `collect_book.py` from your own network using an exact reviewed Polymarket market slug. The one-row financial CSV must have all financial columns plus `rule_verified=true`, `settlement_datetime`, `strike_price`, and `feature_asof_timestamp`. The collector uses public Gamma and CLOB `/book` reads only, checks book age/identity/depth, does not place orders, and rejects stale/expired/mismatched contracts. API integration has not been end-to-end tested in the restricted development environment. Example:

   ```bash
   python collect_book.py --slug REVIEWED_MARKET_SLUG --features finance_row.csv --output current_snapshot.csv
   ```
4. Import the current snapshot using **Record paper snapshot**. The app only simulates fills at fresh, direct displayed ask and depth (no guarantee); 0.5% fixed risk per contract, 3% per settlement date and 5% across locked capital, $0.01/share assumed cost and 5 percentage point minimum net edge. No Kelly optimizer or real order integration.
5. After independently verifying settlement, import `market_id,outcome_yes,label_available_timestamp,evidence` via **Record verified outcome**. Actual paper accounting recognizes payout when entered, no disclosure of future results. Duplicate IDs are skipped; open positions reserve simulated cash until settlement. Do not mix this ledger with the original 17 unclosed v3 trades.

## Metrics and testing

ROI = end equity / initial capital − 1, separate from P&L / deployed capital. Calendar-day Sharpe and Sortino use 365-day scaling, zero risk-free benchmark, weekends/no-trade days included. Daily and event **realized/cost-basis** MDD ignore mark-to-market losses on open contracts. Annualized return is unstable with short samples. Accuracy, AUC, Brier, BSS, log loss, ECE, date-clustered bootstrap confidence interval, equity curve, win rate, PF, turnover, locked capital, fee sensitivity, and trade logs are included. Results do not imply execution or an investment recommendation.

```bash
python -m unittest discover -s tests -v
python run_report.py --mode cache --csv reference/v3_historical_snapshots.csv --output my_cache_report.json
python run_report.py --mode demo --output my_synthetic_test.json
```

The CI workflow runs tests on PRs; it does not continuously fetch markets or trade. No historical book or full feature-vintage dataset is included. The canonical raw cache is retained for research reproducibility. The final submission folder contains the approved paper-only ledger snapshots and documented limitations. No real account, payment or credential data are included.

API documentation: [Gamma market by slug](https://docs.polymarket.com/api-reference/markets/get-market-by-slug), [public order book](https://docs.polymarket.com/api-reference/market-data/get-order-book).
