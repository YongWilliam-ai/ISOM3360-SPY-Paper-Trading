# ISOM3360 Group 25 — SPY prediction markets

**Forecasting SPY Closing Price Outcomes on Polymarket**

HKUST · ISOM3360 Data Mining for Business Analytics · Fall 2026

William Yong, Ricky Chung, Donald Leung and Carlin

## Final submission

| Document | Description |
| --- | --- |
| [Final report (PDF)](./ISOM3360_Final_Report.pdf) | Eight-page main report, references and appendices |
| [Editable report (Word)](./ISOM3360_Final_Report.docx) | Times New Roman, academic layout |
| [Group25_Appendix.xlsx](./results/Group25_Appendix.xlsx) | Model comparisons, tuning, backtests, paper-trade records and data-quality checks |
| [Supplementary materials ZIP](./ISOM3360_Supplementary_Materials.zip) | Offline copy of supporting research files |

## Research findings

The project investigates whether financial predictors and statistical models can improve market-implied SPY settlement probabilities, and whether the resulting signals have economic value under simulated execution. We compare a market benchmark, option-pricing proxies and several data-mining methods. The research progresses from simple models through feature engineering, chronological validation and trading simulations.

| Final v4.1 reported comparison | CV Brier | Daily test Brier | Simulated ROI | Sharpe |
| --- | ---: | ---: | ---: | ---: |
| Polymarket | — | 0.06591 | — | — |
| Logistic L1 (training-CV selection) | 0.06759 | 0.04925 | +43.82% | 5.87 |
| Logistic L2 (test-best comparison) | 0.06763 | 0.04774 | +48.86% | 5.99 |
| Random Forest | 0.07153 | 0.06249 | +12.35% | 2.25 |

Source: [original v4.1 results](./results/v4_1_Backtest_Report_ORIGINAL.html), [Group25 appendix, 4_v41_Results](./results/Group25_Appendix.xlsx). Historical trading results assume indicative prices, quarter-Kelly allocation and $0.01/share cost; they are hypothetical. The report's Appendix B contains the full 15-row comparison.

For the live paper pilots, the no-early-exit RF ledger records 38 entries, 18 closed and $170.38 realised P&L; the auto/early-exit ledger records 22 entries, four closed and $10.86 realised P&L. Relative to separate $10,000 starting NAVs, realised returns are 1.70% and 0.11%. These earlier-model pilots investigate implementation; they are distinct from the v4.1 L1 historical study and do not isolate the causal impact of early exits.

## Research materials

| Materials | Purpose |
| --- | --- |
| [Canonical market cache](./data/canonical/v3_historical_snapshots.csv) | 1,639 original historical rows; 1,318 valid prices |
| [V3 notebook](./notebooks/ISOM3360_SPY_Polymarket_Quant_v3_PARTIAL_OUTPUTS.ipynb) | Earlier feature and model development |
| [V4.1 notebook](./notebooks/ISOM3360_SPY_Polymarket_Quant_v4_1_REPORTED.ipynb) | Final research specifications and tuning grids |
| [Original HTML comparison](./results/v4_1_Backtest_Report_ORIGINAL.html) | Reported final model performance |
| [Latest RF ledger](./live/rf_snapshot_38/paper_trades_ledger.csv) | No-early-exit pilot |
| [Auto ledger](./live/auto_snapshot_22/paper_trades_ledger.csv) | Early-exit pilot |
| [Model identification log](./live/rf_snapshot_28/model_identification_log_excerpt.txt) | Cached RF model and training timestamp |
| [Source manifest](./source_manifest_sha256.txt) | File origins and SHA-256 checksums |

The `live` directory also retains both paper-trader sources, portfolio states and intermediate RF snapshots (17 and 28 entries), which overlap the 38-entry ledger. The archived RF model is provenance only; do not deserialize untrusted pickle files. The later duplicate-cache variant is kept in `data/qa_only_DO_NOT_TRAIN` solely for sample-construction comparison.

## Reading and reproducing the results

1. Start with the PDF and the companion workbook. `Version_Map` gives the four research stages; `Scorecard`, `2_v3_Backtest_CV`, `4_v41_Results` and `4_v41_Friction` give model and trading comparisons. The two `4_Live_*_Ledger` sheets preserve the latest raw paper records.
2. `Data_QA` documents the original cache and reported 27 August test cutoff. The common benchmark on the 385-contract cohort gives equal-date Brier 0.06590571. The alternative split-before-filter order in the notebook yields 198 valid test observations on this cache. The final model figures are the original reported HTML results; complete feature inputs, selected v4.1 parameters and saved run outputs are not available for independent replication.
3. `3_v4_Replay`, `3_v4_Trades` and `3_v4_Equity` document the separate price-only ridge-logistic experiment. It reconciles to $9,894.55 ending NAV and is not the full-feature model.
4. Appendix C of the report discusses evaluation scope, including chronological validation, label availability, model/version matching, and the limits of indicative historical execution. Live marked-to-market Sharpe and drawdown cannot be estimated from the provided ledgers.

All trading in this study uses simulated capital. No real-money execution or persistent alpha is established.
