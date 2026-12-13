# USD Point-in-Time Audit

## Scope
- Strict target months: 2014-04 to 2026-11 (152 monthly targets).
- Execution date: last CSI500 trading day of the month immediately before the target month (prior-close convention).
- Feature month: target month minus two months.
- Before the first new-method monthly G.5 release on 2019-03-01: TWEXBMTH (goods-only broad dollar index).
- From the 2019-03-01 monthly release onward: TWEXBGSMTH (new broad goods-and-services index).
- Each historical training observation is recomputed from the ALFRED as-of snapshot requested at that target execution date.

## Important limitation
- The strict target sample starts in April 2014; its first decision-date snapshot is 2014-03-31. The 2007-2014 segment remains outside the strict PIT comparison.
- FRED_API_KEY is required as a GitHub Actions repository secret; it is never committed to the repository or printed in logs.
- The Fed methodology change took effect on 2019-02-04, but this monthly strategy switches to the new monthly series only after its first G.5 monthly publication on 2019-03-01. The snapshots are requested directly for each execution date; this is not a complete daily archive of every intervening data revision.
- This is a USD-only PIT reconstruction. FX and yield-spread inputs have not yet been converted to historical vintages.

## Results
- Targets: 152
- Old-series targets: 60
- New-series targets: 92
- Prediction-signal sign changes between historical as-of snapshots and current values (same series): 0
- Mean absolute prediction-signal change across sampled as-of snapshots: 0.031019 percentage points.
- Maximum absolute prediction-signal change across sampled as-of snapshots: 0.898105 percentage points.
- Prediction-signal sign changes caused by methodology gap: 2
- Mean absolute methodology gap: 0.036674 percentage points.
- Maximum absolute methodology gap: 0.958239 percentage points.
- Historical training-feature sign changes between historical as-of snapshots and current values: 6
- Mean absolute training-feature change across sampled as-of snapshots: 0.005772 percentage points.
- Maximum absolute training-feature change across sampled as-of snapshots: 0.173114 percentage points.
- Old-method training rows: 6750; methodology sign flips versus new series: 78.
- Old-method mean/max absolute gap versus new series: 0.085995 / 0.958239 percentage points.

## Files
- TWEXBMTH_asof_snapshot_matrix.csv / TWEXBGSMTH_asof_snapshot_matrix.csv: sampled ALFRED as-of snapshot matrices.
- pit_usd_historical_feature_panel.csv: as-of historical feature values for every target-month fit.
- pit_usd_prediction_signal_comparison.csv: prediction-row feature comparison.
- all_observation_snapshot_detail.csv: observation-level changes across sampled decision-date snapshots.
- official_g5_release_crosschecks.csv and g5_vs_alfred_asof_crosscheck.csv: official G.5 values compared with the nearest sampled ALFRED snapshots before and after release; later sampled matches do not establish intraday FRED ingestion time.
- fred_current_vs_alfred_latest.csv: current-date ALFRED snapshot versus current FRED comparison.

No strategy parameters or original research files were modified.
