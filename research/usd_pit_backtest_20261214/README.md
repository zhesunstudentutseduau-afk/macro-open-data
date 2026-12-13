# USD PIT sensitivity backtest

## Matched-sample design
- Targets: 2014-04 through 2026-11 (152 months).
- Same monthly target months, target t+2, and at least 58 training observations in all three scenarios.
- The 36 yield-spread pair models and FX_ONLY comparator are preserved.
- The expanding nested model selector is preserved; it selects using historical strategy returns available through the prior selection cutoff.
- One-way transaction cost: 0.10 percentage points.

## Three scenarios
1. uniform_current_new_series: current new broad USD index used across the entire historical sample.
2. current_same_series_method: latest current values, but old goods-only index before the first new-method monthly G.5 release on 2019-03-01 and new goods-and-services index thereafter.
3. pit_asof_vintage: historical index definition plus the ALFRED as-of snapshot requested on each target execution date.

## Interpretation
- Scenario 2 minus scenario 1 isolates the historical index-definition/methodology effect, subject to the unchanged FX and yield inputs.
- Scenario 3 minus scenario 2 isolates USD-index vintage-revision effects, subject to the unchanged FX and yield inputs.
- Scenario 3 is a partial PIT test, not a full PIT backtest. FX and Chinese/US yield-spread features remain current-vintage.
- Compare matched target windows only. The 2014-04 to 2026-11 sample is shorter than the existing 2012-03 to 2026-11 extension.

## Outputs
- usd_pit_sensitivity_monthly.csv: all monthly candidate strategy predictions and returns.
- usd_pit_sensitivity_nested.csv: expanding nested-selector returns.
- usd_pit_sensitivity_summary.csv: full metrics by scenario/model/period.
- usd_pit_sensitivity_comparison.csv: matched-sample performance deltas.
- usd_pit_sensitivity_top10.csv: top ten by cumulative excess for each selected scenario/window.
- usd_pit_signal_audit.csv: per-target signal values and vintages.
- audit_summary.json: run parameters and feature revision diagnostics.

No existing strategy code, source data, or historical research output is overwritten.
