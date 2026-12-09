#!/usr/bin/env python3
"""CSI500 weekly Experiment B extension using archived V8 OLS definition.

GitHub Actions runs this with the repository's archived CSVs and updated bond database.
Do not call synthetic/demo runs real investment results.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, warnings, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('research/weekly_index_only')
BASELINE=ROOT/'cumulative_v8'/'weekly_cumulative_v8.py'
BASELINE_PRED=ROOT/'cumulative_v8'/'all_oos_forecasts_and_windows.csv'
DATE_MIN=pd.Timestamp('2021-03-05')
NOV_START=pd.Timestamp('2026-11-01')
HORIZONS=(1,2,4,8)


def save(df,path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')


def hsh(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_input(path, expected_sha, out):
    """Recover immutable V8 inputs by recorded SHA, using full Git history if needed."""
    if hsh(path)==expected_sha:
        return path, 'current_file_matches_V8_SHA256'
    log=subprocess.run(['git','log','--all','--format=%H','--',str(path)],capture_output=True,text=True)
    for commit in dict.fromkeys(log.stdout.splitlines()):
        got=subprocess.run(['git','show',commit+':'+str(path)],capture_output=True)
        if got.returncode==0 and hashlib.sha256(got.stdout).hexdigest()==expected_sha:
            dest=out/'v8_input_snapshot'/path.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(got.stdout)
            return dest,commit
    return None,'V8_SHA256_NOT_FOUND; new forecasts use current input history'


def restore_inputs(source_fac,source_daily,out):
    meta_path=BASELINE.parent/'META.json'
    meta=json.loads(meta_path.read_text(encoding='utf-8-sig'))
    hashes={x['file']:x['sha256'] for x in meta['inputs']}
    cutoff=pd.Timestamp(meta['signal_friday_latest_complete'])
    audit={}
    paths=[]
    for path,col in [(source_fac,'week_end'),(source_daily,'date')]:
        old, origin=original_input(path,hashes[path.name],out)
        new=pd.read_csv(path,encoding='utf-8-sig',parse_dates=[col])
        if old is not None:
            historical=pd.read_csv(old,encoding='utf-8-sig',parse_dates=[col])
            # Keep the exact old factor rows through the final archived signal; preserve
            # the complete old price history and append only dates not yet in that snapshot.
            boundary=cutoff if col=='week_end' else historical[col].max()
            prior=historical.loc[historical[col]<=boundary]
            merged=pd.concat([prior,new.loc[new[col]>boundary]],ignore_index=True).sort_values(col)
        else:
            boundary=None
            merged=new
        dest=out/('merged_'+path.name)
        # Full round-trip float precision, not the shortened presentation CSV format.
        merged.to_csv(dest,index=False,encoding='utf-8-sig')
        audit[path.name]={'recorded_v8_sha256':hashes[path.name], 'current_sha256':hsh(path),
                         'recovered_v8_sha256':hsh(old) if old else None,'source':origin,
                         'preserved_through':str(boundary) if boundary is not None else None}
        paths.append(dest)
    (out/'V8_input_snapshot_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return paths[0],paths[1],audit


def fetch_bonds(out, csv_override=None):
    if csv_override:
        b=pd.read_csv(csv_override,encoding='utf-8-sig')
        source=f'USER_TEST_OVERRIDE:{csv_override}'
    else:
        path=Path('data/china_us_yields_daily.csv')
        b=pd.read_csv(path,encoding='utf-8-sig').rename(columns={'CN_5Y_pct':'中国国债收益率5年','US_5Y_pct':'美国国债收益率5年'})
        source='GitHub data/china_us_yields_daily.csv (AKShare/Eastmoney; SHA256 '+hsh(path)+')'
    b['date']=pd.to_datetime(b['日期'],errors='coerce')
    for c in ('中国国债收益率5年','美国国债收益率5年'):
        b[c]=pd.to_numeric(b[c],errors='coerce')
    b=b.dropna(subset=['date']).sort_values('date').drop_duplicates('date',keep='last')
    b=b[(b.date>=pd.Timestamp('2026-10-19'))&(b.date<pd.Timestamp('2026-12-01'))&(b.date.dt.dayofweek<5)]
    if b.empty or b.date.max()<pd.Timestamp('2026-11-27'):
        raise RuntimeError('Repository source lacks complete 2026-Nov bond dates; latest='+str(b.date.max()))
    # Do not silently switch yields to a different scale.
    for c in ('中国国债收益率5年','美国国债收益率5年'):
        series=b[c].dropna()
        if not len(series) or not series.between(.1,20).all():
            raise ValueError(f'Unexpected yield scale or missing values in {c}')
    save(b[['date','中国国债收益率5年','美国国债收益率5年']],out/'raw_bonds_2026OctNov_from_AKShare.csv')
    return b,source


def patch_factors(source_fac,b,src,out):
    orig=pd.read_csv(source_fac,encoding='utf-8-sig',parse_dates=['week_end'])
    fac=orig.copy().sort_values('week_end').reset_index(drop=True)
    b=b.copy()
    b['week_end']=b.date+pd.to_timedelta(4-b.date.dt.weekday,unit='D')
    monthly=b.groupby('week_end').agg(CN_5Y_last=('中国国债收益率5年',lambda x:x.dropna().iloc[-1] if x.notna().any() else np.nan),
                                      US_5Y_avg=('美国国债收益率5年','mean'),
                                      CN_observations=('中国国债收益率5年','count'),US_observations=('美国国债收益率5年','count')).reset_index()
    # Audit source overlap with archived 2026-10-23/30, where both should be same Eastmoney yields.
    checks=[]
    for rec in monthly.itertuples(index=False):
        if rec.week_end < NOV_START and rec.week_end in set(fac.week_end):
            old=fac.loc[fac.week_end==rec.week_end].iloc[0]
            for col in ('CN_5Y_last','US_5Y_avg'):
                observed=float(getattr(rec,col)); oldval=float(old[col])
                diff=abs(observed-oldval)
                checks.append({'week_end':rec.week_end,'yield_field':col,'archived':oldval,'fresh':observed,'abs_diff_pp':diff})
                if np.isfinite(diff) and diff>.15:
                    raise ValueError(f'Bond source does NOT match archived yields at {rec.week_end.date()} {col}: {oldval} vs {observed}; cannot mix sources')
    save(pd.DataFrame(checks),out/'bond_overlap_check.csv')
    patches=[]
    for rec in monthly.itertuples(index=False):
        week=pd.Timestamp(rec.week_end)
        if week<NOV_START or week>pd.Timestamp('2026-11-27'):continue
        if rec.CN_observations<1 or rec.US_observations<1:
            raise ValueError(f'Missing 5Y China or US bond observations for {week.date()}')
        i=fac.index[fac.week_end==week]
        if len(i)!=1:raise ValueError(f'Expected one archived factor week for {week.date()}')
        i=int(i[0]);prev=fac.iloc[i-1]
        if not np.isfinite(prev['bond_spread_5Y']):
            raise ValueError(f'Cannot compute change: previous spread missing on {prev.week_end.date()}')
        fac.at[i,'CN_5Y_last']=float(rec.CN_5Y_last)
        fac.at[i,'US_5Y_avg']=float(rec.US_5Y_avg)
        spread=float(rec.CN_5Y_last-rec.US_5Y_avg)
        fac.at[i,'bond_spread_5Y']=spread
        fac.at[i,'d_spread_5Y']=spread-float(prev['bond_spread_5Y'])
        patches.append({'week_end':week,'CN_5Y_last':rec.CN_5Y_last,'US_5Y_avg':rec.US_5Y_avg,
                        'd_spread_5Y':fac.at[i,'d_spread_5Y'],
                        'fx_log_change':fac.at[i,'fx_log_change'],
                        'dollar_log_change':fac.at[i,'dollar_log_change'],
                        'CN_observations':rec.CN_observations,'US_observations':rec.US_observations,
                        'bond_source':src})
    additions=pd.DataFrame(patches)
    required=pd.date_range('2026-11-06','2026-11-27',freq='W-FRI')
    have=set(additions.week_end) if not additions.empty else set()
    if not set(required).issubset(have):
        raise ValueError('Incomplete November bond weeks '+str(set(required)-have))
    important=fac[fac.week_end.isin(required)]
    if not np.isfinite(important[['d_spread_5Y','fx_log_change','dollar_log_change']].to_numpy(float)).all():
        raise ValueError('Missing one or more 2026-Nov three-factor inputs even after bond refresh')
    save(fac,out/'weekly_macro_factors_B_nov_repaired.csv')
    save(additions,out/'nov2026_weekly_factors_added.csv')
    return fac,additions


def clean_daily(src,out):
    df=pd.read_csv(src,encoding='utf-8-sig',parse_dates=['date']).sort_values('date')
    df=df[(df.date.dt.weekday<5)&(df.date!=pd.Timestamp('2016-01-01'))].copy()
    if df.date.duplicated().any():raise ValueError('duplicate index dates')
    if not df[['open','close']].gt(0).all().all():raise ValueError('index prices <=0')
    # A partial current week is NOT a complete week: prevent using 2026-12-01,02 as the Dec04 close.
    today_last=df.date.max()
    friday=today_last-pd.Timedelta(days=int((today_last.weekday()-4)%7))
    if friday>today_last:friday-=pd.Timedelta(days=7)
    df=df[df.date<=friday].copy()
    if df.date.max()<pd.Timestamp('2026-11-27'):
        raise ValueError('Index archive lacks full November 2026 close series')
    save(df,out/'index_daily_complete_weeks_only.csv')
    return df,friday


def get_v8():
    if not BASELINE.exists():raise FileNotFoundError('Original V8 historical research code missing: '+str(BASELINE))
    spec=importlib.util.spec_from_file_location('original_csi500_v8',BASELINE)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.MODELS={'B':'d_spread_5Y'}
    m.WINDOWS={'expanding':None}
    return m


def make_panel(fac,daily,mod,out):
    targets=mod.make_targets(fac,daily)
    pred,coef,_=mod.estimate(fac,targets)
    pred=pred[(pred.model=='B')&(pred.window=='expanding')].copy()
    # Compare EVERY archived B expanding forecast, not four rounded hard-coded samples.
    # Never replace the previously issued historical predictions with a rerun.
    ref=pd.read_csv(BASELINE_PRED,encoding='utf-8-sig',parse_dates=['signal_week','entry_day','exit_day'])
    ref=ref[(ref.model=='B')&(ref.window=='expanding')].copy()
    keys=['signal_week','horizon_weeks']
    if ref.empty or ref.duplicated(keys).any():raise ValueError('Invalid original B forecast archive')
    cols=['pred_cumulative_pct','naive_cumulative_pct','train_n','train_r2','train_adj_r2']
    audit=ref[keys+cols+['actual_cumulative_pct']].merge(pred[keys+cols+['actual_cumulative_pct']],on=keys,how='left',suffixes=('_archived','_recomputed'),validate='one_to_one',indicator=True)
    audit['prediction_diff_pp']=audit.pred_cumulative_pct_recomputed-audit.pred_cumulative_pct_archived
    audit['actual_diff_pp']=audit.actual_cumulative_pct_recomputed-audit.actual_cumulative_pct_archived
    audit['prediction_sign_changed']=np.where(audit.pred_cumulative_pct_recomputed.notna(),(audit.pred_cumulative_pct_recomputed>0)!=(audit.pred_cumulative_pct_archived>0),np.nan)
    audit['train_n_changed']=audit.train_n_archived!=audit.train_n_recomputed
    save(audit,out/'V8_all_historical_forecast_comparison.csv')
    save(pred,out/'B_all_recomputed_forecasts_diagnostic.csv')
    summary={'archived_rows':len(ref),'matched_rows':int((audit._merge=='both').sum()),
             'max_abs_prediction_diff_pp':float(audit.prediction_diff_pp.abs().max()),
             'max_abs_actual_diff_pp':float(audit.actual_diff_pp.abs().max()),
             'sign_changes':int((audit.prediction_sign_changed==1).sum()),
             'training_count_changes':int(audit.train_n_changed.sum())}
    (out/'V8_forecast_comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('V8 overlap audit:',summary)
    # Original model outputs remain authoritative through the last archived signal.
    # Retain newly calculated predictions only for dates beyond that point.
    cutoff=ref.signal_week.max()
    pred=pred.loc[pred.signal_week>cutoff].copy()
    pred['forecast_origin']='EXTENSION_RECOMPUTED'
    ref['forecast_origin']='V8_ARCHIVED_UNCHANGED'
    pred=pd.concat([ref,pred],ignore_index=True)
    # Preserve historical rolling coefficients too, if their archive exists.
    coef_file=BASELINE.parent/'rolling_ols_coefficients_hac.csv'
    if coef_file.exists():
        old_coef=pd.read_csv(coef_file,encoding='utf-8-sig',parse_dates=['signal_week'])
        old_coef=old_coef[(old_coef.model=='B')&(old_coef.signal_week<=cutoff)].copy()
        old_coef['forecast_origin']='V8_ARCHIVED_UNCHANGED'
        coef=coef.loc[coef.signal_week>cutoff].copy()
        coef['forecast_origin']='EXTENSION_RECOMPUTED'
        coef=pd.concat([old_coef,coef],ignore_index=True)
    else:
        coef['forecast_origin']='RECOMPUTED_DIAGNOSTIC_ONLY'
    targets=targets[targets.horizon_weeks.isin(HORIZONS)].copy()
    pred=pred.rename(columns={'actual_cumulative_pct':'archived_actual_pct'})
    panel=targets.merge(pred[keys+cols+['forecast_origin','archived_actual_pct']],
                        on=keys,how='left',validate='one_to_one')
    if panel.loc[panel.forecast_origin=='V8_ARCHIVED_UNCHANGED'].shape[0]!=len(ref):
        raise ValueError('Archived forecast dates missing from extended target grid')
    panel=panel[panel.signal_week>=DATE_MIN].copy().sort_values(['horizon_weeks','signal_week'])
    # Retain actuals already realized in the archived run; fill pending targets from new data.
    panel['recomputed_actual_pct']=panel.cumulative_realized_pct
    frozen=(panel.forecast_origin=='V8_ARCHIVED_UNCHANGED')&panel.archived_actual_pct.notna()
    panel.loc[frozen,'cumulative_realized_pct']=panel.loc[frozen,'archived_actual_pct']
    panel['actual_origin']=np.where(frozen,'V8_ARCHIVED_UNCHANGED',np.where(panel.cumulative_realized_pct.notna(),'EXTENDED_INDEX_DATA','UNREALIZED'))
    panel['target_week_end']=panel.signal_week+pd.to_timedelta(7*panel.horizon_weeks,unit='D')
    panel['prediction_up']=np.where(panel.pred_cumulative_pct.notna(),panel.pred_cumulative_pct>0,np.nan)
    panel['actual_up']=np.where(panel.cumulative_realized_pct.notna(),panel.cumulative_realized_pct>0,np.nan)
    panel['direction_correct']=np.where(panel.pred_cumulative_pct.notna()&panel.cumulative_realized_pct.notna(),
          (panel.pred_cumulative_pct>0)==(panel.cumulative_realized_pct>0),np.nan)
    panel['prediction_error_pp']=panel.pred_cumulative_pct-panel.cumulative_realized_pct
    panel['status']=np.select([panel.pred_cumulative_pct.isna(),panel.cumulative_realized_pct.isna()],
                               ['MISSING_MACRO_OR_TRAINING','FORECAST_NOT_YET_REALIZED'],'COMPLETED')
    panel['target_year']=panel.target_week_end.dt.year
    # Actual close-to-close weekly index return (different from research target: next Monday OPEN to Friday CLOSE).
    wk=daily.assign(week_end=daily.date+pd.to_timedelta(4-daily.date.dt.weekday,unit='D')).groupby('week_end').agg(week_close=('close','last')).sort_index()
    wk['index_close_to_close_pct']=100*wk.week_close.pct_change()
    panel=panel.merge(wk[['index_close_to_close_pct']],left_on='target_week_end',right_index=True,how='left')
    return panel,coef


def strategy_one_week(panel):
    q=panel[panel.horizon_weeks==1].sort_values('signal_week').copy()
    q['stock_weight']=np.where(q.pred_cumulative_pct.notna(),(q.pred_cumulative_pct>0).astype(float),np.nan)
    q['switch_fee_pct']=np.nan;q['strategy_week_return_pct']=np.nan
    prev=0.0;nav=1.;bmnav=1.;navs=[];bnvs=[]
    for row in q.itertuples():
        if not (np.isfinite(row.pred_cumulative_pct) and np.isfinite(row.cumulative_realized_pct)):
            navs.append(np.nan);bnvs.append(np.nan);continue
        pos=float(row.pred_cumulative_pct>0)
        cost=.1 if pos!=prev else 0.0
        ret=pos*float(row.cumulative_realized_pct)-cost
        nav*=1+ret/100
        bmnav*=1+float(row.cumulative_realized_pct)/100
        q.at[row.Index,'switch_fee_pct']=cost
        q.at[row.Index,'strategy_week_return_pct']=ret
        navs.append(nav);bnvs.append(bmnav)
        prev=pos
    q['strategy_nav_proxy']=navs
    q['matched_benchmark_nav_week_intraday']=bnvs
    q['strategy_cumulative_return_pct']=(q.strategy_nav_proxy-1)*100
    q['matched_benchmark_cumulative_pct']=(q.matched_benchmark_nav_week_intraday-1)*100
    return q


def statistics(panel,strategy):
    reports=[]
    for h,g0 in panel.groupby('horizon_weeks'):
        g=g0[g0.status=='COMPLETED'].sort_values('signal_week')
        if not len(g):continue
        p=g.pred_cumulative_pct.to_numpy(float)
        a=g.cumulative_realized_pct.to_numpy(float)
        n=g.naive_cumulative_pct.to_numpy(float)
        reports.append({'horizon_weeks':h,'n_completed':len(g),'first_signal':str(g.signal_week.min().date()),
                        'last_realized_signal':str(g.signal_week.max().date()),
                        'direction_hit_pct':100*np.mean((p>0)==(a>0)),
                        'naive_direction_hit_pct':100*np.mean((n>0)==(a>0)),
                        'rmse_pctpoints':float(np.sqrt(np.mean((p-a)**2))),
                        'mae_pctpoints':float(np.mean(abs(p-a))),
                        'oos_r2_vs_naive':float(1-np.sum((p-a)**2)/np.sum((n-a)**2)) if np.sum((n-a)**2)>0 else np.nan,
                        'prediction_up_share_pct':100*np.mean(p>0)})
    metrics=pd.DataFrame(reports)
    selected=strategy[strategy.strategy_week_return_pct.notna()]
    if not selected.empty:
        metrics['one_week_strategy_cum_pct']=np.where(metrics.horizon_weeks==1, float(selected.strategy_cumulative_return_pct.iloc[-1]),np.nan)
        metrics['one_week_matched_index_cum_pct']=np.where(metrics.horizon_weeks==1, float(selected.matched_benchmark_cumulative_pct.iloc[-1]),np.nan)
    monthly=(selected.assign(month=selected.target_week_end.dt.strftime('%Y-%m')).groupby('month')
            .agg(weeks=('signal_week','size'),correct=('direction_correct','sum'),
                 monthly_proxy_strategy_pct=('strategy_week_return_pct',lambda x:100*(np.prod(1+x/100)-1)),
                 monthly_matched_proxy_index_pct=('cumulative_realized_pct',lambda x:100*(np.prod(1+x/100)-1)))
            .reset_index())
    monthly['direction_accuracy_pct']=100*monthly.correct/monthly.weeks
    years=(selected.assign(year=selected.target_year).groupby('year')
           .agg(weeks=('signal_week','size'),correct=('direction_correct','sum'),
                strategy_pct=('strategy_week_return_pct',lambda x:100*(np.prod(1+x/100)-1)),
                matched_index_pct=('cumulative_realized_pct',lambda x:100*(np.prod(1+x/100)-1)))
           .reset_index())
    years['hit_pct']=100*years.correct/years.weeks
    return metrics,monthly,years


def run(output,bond_override=None):
    output.mkdir(parents=True,exist_ok=True)
    source_fac=ROOT/'weekly_macro_factors.csv'
    source_daily=ROOT/'csi500_index_daily.csv'
    if not source_fac.exists() or not source_daily.exists():
        raise FileNotFoundError('Missing research data in repository. Run from repository root.')
    b,src=fetch_bonds(output,bond_override)
    fac_input,daily_input,snapshot_audit=restore_inputs(source_fac,source_daily,output)
    fac,additions=patch_factors(fac_input,b,src,output)
    daily,last_complete=clean_daily(daily_input,output)
    mod=get_v8()
    panel,coef=make_panel(fac,daily,mod,output)
    required_signals=pd.date_range('2026-10-30','2026-11-27',freq='W-FRI')
    new=panel[panel.signal_week.isin(required_signals)]
    if len(new)!=len(required_signals)*len(HORIZONS) or new.pred_cumulative_pct.isna().any():
        raise ValueError('Incomplete extension forecasts for October 30 through November 27')
    one=strategy_one_week(panel)
    if one.loc[one.target_week_end.isin(pd.date_range('2026-11-06','2026-11-27',freq='W-FRI')),'status'].ne('COMPLETED').any():
        raise ValueError('Incomplete November one-week actuals')
    metrics,monthly,years=statistics(panel,one)
    save(panel,output/'B_all_weeks_four_horizons_forecast_vs_actual.csv')
    save(one,output/'B_1week_FULL_history_forecast_actual_strategy.csv')
    save(one[one.target_week_end>=pd.Timestamp('2026-09-04')],output/'B_1week_since_2026_September.csv')
    save(panel[(panel.target_week_end>=pd.Timestamp('2026-09-04'))],output/'B_all_horizons_since_2026_September.csv')
    save(coef,output/'B_rolling_OLS_coefficients_HAC.csv')
    save(metrics,output/'B_forecast_accuracy_overview.csv')
    save(monthly,output/'B_1week_monthly_return_summary.csv')
    save(years,output/'B_1week_annual_return_summary.csv')
    last_signal=panel.loc[panel.pred_cumulative_pct.notna(),'signal_week'].max()
    prov={'model':'Experiment B, ORIGINAL Weekly V8 OLS','horizons_weeks':list(HORIZONS),
          'original_weekly_factors_sha256':hsh(source_fac),'original_index_daily_sha256':hsh(source_daily),
          'original_v8_source_sha256':hsh(BASELINE),'historical_snapshot_audit':snapshot_audit,'archived_forecast_sha256':hsh(BASELINE_PRED),'five_year_bond_extension_source':src,
          'new_bond_weeks':len(additions),'index_last_date_in_archive':str(pd.read_csv(source_daily).date.max()),
          'last_completed_target_week':str(last_complete.date()),'last_available_full_factor_signal':str(last_signal.date()),
          'note':'Retrospective historical data, not audited contemporaneous data vintages. No ETF or real trading verification.'}
    (output/'PROVENANCE.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# 中证500：实验B周频更新至2026年11月（2021年3月开始，完整逐周）','',
       '## 口径（严格沿用已存档V8）','',
       '- B三因子：Δ(中国5年国债当周最后可得值 − 美国5年国债当周均值)；USD/CNY周均汇率对数变动；广义美元指数周均对数变动。',
       '- OLS扩展窗口，最少130有效历史已完成目标；每个信号预测未来1/2/4/8周的**累计**指数价格涨跌。',
       '- 每周收盘后信号，下一中国交易日开盘入场，目标周最后交易日收盘出场；不是当周周五收盘到下周周五收盘。',
       '- 2026年11月债券数据使用已更新的GitHub国债数据库（AKShare/东方财富）；原V8历史预测及已实现收益保持存档值；优先恢复SHA256匹配的原始输入。若找不到历史输入，则新信号用当前历史数据重算，并在审计文件标明。',
       '- 截止到完整交易周：'+str(last_complete.date())+'；对没有完整实际收盘的未来预测，保持空缺不参与方向准确率。','',
       '## 历史一致性审计','', (output/'V8_forecast_comparison_summary.json').read_text(), '', '历史预测使用存档值；重新计算差异完整保留于V8_all_historical_forecast_comparison.csv，不用新值替代。','', '## 四种预测期限全部实际结果','',metrics.to_string(index=False,float_format=lambda x:f'{x:.5f}'),'',
       '## 最新B一周周期（真实已结束目标周）','',
       one[one.status=='COMPLETED'].tail(12)[['signal_week','target_week_end','pred_cumulative_pct','cumulative_realized_pct','direction_correct','stock_weight','strategy_week_return_pct','strategy_cumulative_return_pct']].to_string(index=False,float_format=lambda x:f'{x:.5f}'),'',
       '## 最近12个月月度（注意仅按周内开盘-收盘收益连乘，周末缺口未覆盖）','',
       monthly.tail(12).to_string(index=False,float_format=lambda x:f'{x:.4f}'),'',
       '## 重要交易回测限制','',
       '- **只有1周模型构造每周不重叠的简化策略**，h=2/4/8目标相互重叠，禁止把每个信号的累计收益连续相乘。',
       '- 周收益模拟采用下个周首交易日开盘到该周最后交易日收盘，**不包括跨周隔夜/周末跳空**，所以策略累计收益不是可复现实盘净值。',
       '- 仓位改变时扣0.1%，只是按原研究假设的简化费用；没有真实ETF基金费、滑点、交易约束。',
       '- 样本外历史回归结果**并不等于当年真实发布的前瞻信号**；汇率与美元指数的实际披露发布时间/数据修订版本尚未独立核验。',
       '- 仅用指数价格作代理，不是指数ETF交易收益。',
       '- 数据来源与SHA256见PROVENANCE.json。','']
    (output/'B_WEEKLY_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print('B_WEEKLY_EXTENSION_OK',json.dumps({'last_complete_week':str(last_complete.date()),'last_signal':str(last_signal.date()),'new_bond_weeks':len(additions),'historical_B_1week_complete':int((one.status=='COMPLETED').sum())},ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'B_extended_nov2026')
    ap.add_argument('--bond-csv',type=Path,default=None)
    a=ap.parse_args()
    run(a.out,a.bond_csv)
