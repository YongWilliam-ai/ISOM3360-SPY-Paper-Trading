# Model audit — ISOM3360 SPY/Polymarket v3 (25 Nov 2026 HKT)

## Verdict

Academic prototype: useful. An independent, timestamp-correct trading benchmark: **not yet established**. Paper testing: appropriate only after separating retrospective exploration from prospective frozen-model observations, improving the cost/fill and capital-reservation model, and validating the market rules. Do not use the existing ROI as expected future return.

### Material findings

| Severity | Evidence in supplied v3 Python | Consequence |
|---|---|---|
| Critical | L1803–1806: `BEST_ML_MODEL_NAME` chosen from `final_eval_df`, sorted by **test** Brier score; L1997–2024 then uses winner to tune threshold | Winner's reported test performance and significance are post-selection; outer test not untouched. |
| Critical | L1641–1642 LSTM mean/std computed over downloaded sequence extending beyond the test period | Direct future information in normalized training inputs. |
| High | L693–722, L1362–1380 split by settlement date, but not label availability vs validation's first **prediction** time | Prior day's label may not yet be known when next day's 24h forecast is made; purging required. |
| High | L1320–1340 regime scaler/K-means fitted across outer train, then reused for earlier inner validation; L1407–1432 L1/MI learned with all outer-train labels before inner folds | Inner CV is contaminated. Same-date strikes grouped is good, but does not solve this. |
| High | L1650–1660 sequence inputs cut at close but normalized with later data; daily bars L417–464 and L1192–1221 stamped 16:00 ET uniformly | Daily index prices may have later publication, vendor revisions and early closes. Adjusted close/FRED history are not point-in-time vintage proof. |
| High | L1900–1994 entry price equals historical YES CLOB sample / 1−YES for NO, plus flat 1¢ cost. No historical bid/ask, depth, partial fill, order latency, or cash lockup | Hypothetical rather than executable backtest; the 6-hour-old quote can be far from tradeable. Daily settlement grouping uses already closed P&L and may reuse unsettled capital. |
| High | L234–260 market endDate and terminal Gamma prices; `pyth_verified=False` by default | Actual SPY valuation close, rule, source, label resolution availability not independently verified. |
| Medium | L1794–1840 bootstrap after winner selection; rows correlated across strikes per date | Reported p=0.3710 is not significant; date bootstrap does not repair selection. Wald inference also ignores date clustering and feature selection. |
| Medium | L1969 annualization from observed settlement dates; fixed one-share ROI uses deployed capital not NAV while other strategy uses account NAV | Sharpe and annual returns not comparable to a daily account return. Short 45-date sample too small for strong conclusions. |
| Medium | L2140 call-spread midpoints called arbitrage | Finite-width spread plus American-style options, contract settlement mismatch, slippage and discrete strike risks mean probability comparison, not riskless arbitrage. |

Good parts: the CLOB helper rejects future timestamps; SPY features do an as-of cutoff; FRED observation strictly earlier date; test split by dates; imputer/scaler inside sklearn pipelines; the label is an outcome not deliberately included in feature list. Those controls are necessary but not enough.

## Original notebook figures (reported, not verified)

1,109 train rows / 101 dates; 495 test rows / 45 dates. The original notebook selected ridge logistic C=0.5 by CV, but selected RF on test. VIX9D is better than every ML model by Brier, and better than RF on reported portfolio return. RF accuracy 89.70%, AUC 0.95596, Brier 0.07990, BSS +1.34%, p=0.3710. PM Brier 0.08099; VIX9D 0.07548 (+6.80% BSS).

| Quarter-Kelly v3 ($10k) | Trades | ROI | P&L | Sharpe | MDD (magnitude) | PF | Win rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 443 | 13.11% | $1,310.62 | 4.36 | 4.04% | 1.62 | 83.75% |
| Weighted soft-vote | 435 | 6.99% | $699.34 | 1.83 | 10.07% | 1.23 | 78.62% |
| XGBoost | 453 | 11.52% | $1,152.36 | 3.57 | 4.20% | 1.48 | 85.21% |
| VIX9D N(d2) | 438 | 19.76% | $1,976.39 | 6.06 | 3.98% | 2.21 | 81.74% |
| BS realized vol | 455 | 13.68% | $1,368.00 | 5.08 | 4.11% | 1.76 | 84.62% |

## Additional findings from supplied Model Bundle

* `v3_historical_snapshots.csv`: 1,639 rows, 1,318 non-missing prices; settlement 20 Apr–23 Nov 2026. Cache contains only eight columns: IDs, timestamps for prediction/settlement, strike, outcome, YES price, error flag. No actual market-price timestamp, no RF input features, no observed label arrival. The pickle is not a reproducible training matrix; it was not deserialized or executed.
* Bundle script `build_or_load_v3_rf_model` refits RF on all cached historical outcomes (different from notebook's outer-train model). That can be fine for a new future freeze, but cannot be compared as the published OOS model. It retains no immutable model version/fold evidence, and source quote timestamps are discarded.
* `run_live_scan` predicts at variable, often few-hours-to-close horizons using intraday spot and latest daily volatility while RF was trained solely at 24h on last available closes. Prior paper entries are same-day expiry; material train/serve mismatch. No fresh CLOB timestamp verification; synthesized NO ask from YES bid may not be available. A missing depth can be treated as unlimited. Defaults silently substitute missing volatility, skew and rate data.
* `execute_paper_trades` adds open positions without deducting reserved cash from `cash_nav`; expiry caps alone do not control aggregate exposure across expiries. `settle_paper_trades` adds P&L to cash but does not show mark-to-market or delayed settlement capital. Cached state: $10,000 start/cash, 17 OPEN positions, $670.87 capital risked, $0 realized P&L. If all positions remain open, $9,329.13 unreserved cash; no realized live ROI, Sharpe or MDD can be inferred. This is only a supplied snapshot, not a current market lookup.

## Provisional price-only replay on user's cache

The new fixed, preregistered test specification uses market probability logit only, not v3 RF, 70/30 date grouping with 48-hour assumed label delay, 5pp net edge, 1¢ assumed per-share cost and 0.5% per contract, 3% same-expiry, 5% aggregate open risk. The corrected engine does not fabricate missing feature or quote timestamps. It accepts cache data only under a clearly separate provisional mode. Results are in `reference/cache_replay_report.json`; 900 training rows, 385 test rows / 37 dates; $10,000 initial capital; 92 calendar days. Includes cash/no-trade and historical base-rate benchmarks. The original RF cannot be independently backtested with this artifact alone.

## Readiness checklist

1. Rebuild timestamped historical feature and quote archive and independently check market rules.
2. Prespecify the model family, features and net-edge threshold; train on labels available before prediction, no test-selected tuning.
3. Run an independent later period with book-level actual asks and depths, settlement observation times, costs and no-trade days. Compare with PM, cash, VIX/BS digital benchmarks; date-level CI and cost sensitivity; marked equity if mark data available.
4. Freeze model and settings before prospective paper observations. Collect at 24h horizon only, record source timestamps and data failures; never interpret unavailable book as a fill.
5. Evaluate at least several dozen independent dates after the freeze, and require robust positive net returns with uncertainty and drawdown limits. No claim of profitability until those checks pass.
