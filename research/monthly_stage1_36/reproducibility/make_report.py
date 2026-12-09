import json, sys, pathlib, pandas as pd
p=pathlib.Path(sys.argv[1]); o=['# CSI500 monthly stage 1: 36 spread specifications','', 'Historical index timing simulation, not a live forecast or ETF return. Primary 66 months preserves old inputs; 69-month extension uses archived Sep FX/USD and Sep-Nov equity returns; uniform daily aggregation is a separate sensitivity.','', 'Inference is exploratory. No independent data-vintage audit. Multiple testing is within the current 36-model family only.','']
for case in ['primary_66m','extended_69m','uniform_daily_66m']:
 q=p/case; s=pd.read_csv(q/'metrics.csv'); z=json.loads((q/'summary.json').read_text()); g=pd.read_csv(q/'groups.csv'); o+=['## '+case,'', '```json',json.dumps(z,indent=2),'```','', '|Model|Gain %|Index %|Excess pp|Hit %|Alpha %/year|HAC p|Holm p|R2 OOS %|Max DD %|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for _,r in s.iterrows(): o.append(f'|{r.model}|{r.cumulative:.2f}|{r["index"]:.2f}|{r.excess_pp:.2f}|{r.hit:.2f}|{r.alpha_annual:.2f}|{r.alpha_p:.4f}|{r.alpha_p_holm:.4f}|{r.oos_r2:.2f}|{r.max_dd:.2f}|')
 o+=['','### Groups','', '|Group|Key|Count|Median gain %|Mean gain %|Beat index|','|---|---|---:|---:|---:|---:|']
 for _,r in g.iterrows(): o.append(f'|{r.group}|{r.key}|{r.models}|{r.median_cumulative:.2f}|{r.mean_cumulative:.2f}|{r.beat_index_n}|')
 o+=['','### Joint block bootstrap (family max mean active return)','', '|Benchmark|Block months|Global p|','|---|---:|---:|']
 b=pd.read_csv(q/'joint_block_bootstrap.csv').groupby(['benchmark','block']).global_max_p.first()
 for (k,l),v in b.items(): o.append(f'|{k}|{l}|{v:.4f}|')
 o+=['']
o+=['## Data audit','', 'See baseline_reproduction.csv, daily_coverage.csv, archived_minus_uniform_yield_levels.csv, PROVENANCE.json.','', 'For each sample: monthly.csv, thresholds_costs.csv, annual.csv, regimes.csv, critical_months.csv, concentration.csv, prediction_correlation.csv, joint_block_bootstrap.csv, fx_only.csv.']
(p/'STAGE1_REPORT.md').write_text('\n'.join(o),encoding='utf8')
