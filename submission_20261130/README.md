# ISOM3360 SPY / Polymarket — final supplementary materials

Submission snapshot: 30 November 2026. Paper simulation only; no real funds or orders.

## Read first

The report and the reconciled workbook distinguish four research versions and two paper-trading strategies. The v4.1 **reported training-CV-selected model is L1 Lasso**, while both live experiments are earlier-model pilots. The v4.1 reported L1 ROI (+43.82%) and Sharpe (5.87) must not be attributed to the live RF or auto ledger. The v4.1 notebook has no saved run outputs; complete point-in-time features were not provided. We preserve reported results rather than claiming independent reproduction.

## File guide

| Directory | Contents |
| --- | --- |
| `data/canonical` | 1,639-row clean historical cache; 1,318 valid YES prices; 385 contract test cohort at Aug 27 cutoff. |
| `data/qa_only_DO_NOT_TRAIN` | Later 1,664-row cache with 25 duplicate IDs; supplied for audit, not training. |
| `notebooks` | v3 research notebook (partial saved outputs) and v4.1 notebook (no saved outputs). |
| `results` | Reconciled Excel and two original reported v4.1 HTML reports. |
| `live` | No-early-exit RF snapshots (17, 28, 38 entries), auto early-exit snapshot (22 entries), state JSON, two paper trader scripts, model identification log excerpt and legacy RF artifact. |
| `source_manifest_sha256.txt` | Exact byte checksums and origin of each source artifact. |

The RF snapshots overlap: 17 ⊂ 28 ⊂ 38. The latest 38 RF entries include 18 closed with realized P&L $170.38; the separate 22 auto entries include 4 take-profit closures with realized P&L $10.86. Do not sum snapshots. Neither pilot tests the v4.1 L1 model. Open positions lack reliable marked NAV, so live portfolio MDD and Sharpe are unavailable. The RF artifact is archived evidence only: pickle deserialization can run code and must not be performed on untrusted files.

## Reproduction and limitations

1. Start with `data/canonical/v3_historical_snapshots.csv` and the `Data_QA` worksheet. The published 27 August cutoff gives 933 training and 385 testing rows among valid quotes, with Polymarket equal-date Brier 0.06590571. The existing notebook's split-before-filter order on this cache gives a different test cohort of 198. A full v4.1 reproduction requires the original processed feature matrix, the actual quote/label availability timestamps, fold IDs, saved predictions and final parameters.
2. Open `results/ISOM3360_Model_Versions_and_Trade_Records_REVISED.xlsx` to inspect the V4 price-only replay, reported v4.1 leaderboard and reconciled live ledger. The v4.1 numbers are team-reported, not rerun from the incomplete cache.
3. For the V4 price-only demonstration, open the [public Backtest Lab](https://isom3360-spy-backtest-lab.artisticheart4.chatgpt.site/) and import the canonical CSV; alternatively the repository root contains the V4 replay implementation. This is not a V4.1 model simulator.
4. Do not execute legacy install scripts or load legacy serialized estimators without verification. Source code is provided for assessment; full live operation is outside the submission claims.

The offline supplementary ZIP contains the same indexed files, so course staff can assess the material without GitHub access. Original ZIP duplicates and obsolete draft reports are excluded; unique research evidence is preserved in its original format.
