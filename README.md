# ISOM3360 Group 25 — SPY Prediction Markets

**Forecasting SPY Closing Price Outcomes on Polymarket**

HKUST · ISOM3360 Data Mining for Business Analytics · Fall 2026

William Yong, Ricky Chung, Donald Leung and Carlin

## Final project submission — 30 November 2026

- [Final report (PDF)](./submission_20261130/ISOM3360_Final_Report.pdf)
- [Final report (Word)](./submission_20261130/ISOM3360_Final_Report.docx)
- [Group25 Appendix (Excel)](./submission_20261130/results/Group25_Appendix.xlsx)
- [Supporting materials (ZIP)](./submission_20261130/ISOM3360_Supplementary_Materials.zip)
- [Research materials and documentation](./submission_20261130/README.md)

Our study compares market-implied probabilities for binary SPY closing-price contracts with option-pricing benchmarks and statistical learning approaches. We select L1-regularised logistic regression using reported chronological training CV and assess forecast performance alongside historical trading simulations.

| V4.1 reported research results | CV Brier | Daily test Brier | Historical simulated ROI |
| --- | ---: | ---: | ---: |
| Polymarket | — | 0.06591 | — |
| Logistic L1 (CV-selected) | 0.06759 | 0.04925 | +43.82% |
| Logistic L2 (test-best) | 0.06763 | 0.04774 | +48.86% |

The final historical model results are reported in the [original backtest HTML](./submission_20261130/results/v4_1_Backtest_Report_ORIGINAL.html). The separately recorded RF and auto paper-trading pilots use earlier model versions; the report identifies these precisely and discusses the scope of the experiments. All trading is simulated.

## Repository structure

| Path | Description |
| --- | --- |
| [`submission_20261130/`](./submission_20261130/README.md) | Final report, notebooks, data, workbook, reported results and paper-trade records |
| [`reference/`](./reference/v3_historical_snapshots.csv) | Original cache and supplementary V4 price-only replay artifacts |
| [`docs/V4_PLATFORM_README.md`](./docs/V4_PLATFORM_README.md) | Documentation of the separate V4 prototype interface; it is not the source of the Group 25 final-model backtest figures |

The final report and supplementary workbook are the primary assessment materials. Begin with those files rather than the earlier prototype.
