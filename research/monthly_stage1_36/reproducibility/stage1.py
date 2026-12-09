import argparse, pathlib, json, hashlib, itertools, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm, binomtest
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore', category=RuntimeWarning)
P=pathlib.Path
TERMS=(2,5,10); METHODS=('avg','end'); START='2021-03'; PRIMARY='2026-08'; THRESH=(-.2,-.1,0,.1,.2,.5); COSTS=(0,.1,.2,.5)

def load_inputs(root, daily=None, monthend=None, partial=False):
    old=pd.read_csv(root/'archive.csv').set_index('month').sort_index(); idx=pd.period_range('2016-01','2026-11',freq='M').astype(str)
    assert list(old.index)==list(idx[:128]); base=old.reindex(idx)
    data=pd.DataFrame(index=idx); data.index.name='month'
    data['fx']=base.USD_CNY_monthly_avg; data['usd']=base.USD_broad_index; data['y']=base.CSI500_month_return_pct
    # Previously archived Dec 9 reconstruction: 9-10 realized returns from October archive, Nov from 6572.73/6266.19.
    data.loc['2026-09',['fx','usd','y']]=[6.7084,119.2152,-6.500672778259842]
    data.loc['2026-10','y']=-15.72219024203918
    data.loc['2026-11','y']=(6572.73/6266.19-1)*100
    arch=pd.DataFrame(index=idx); arch.index.name='month'
    for t,cn,us in [(2,'CN2Y_monthend_pct','US2Y_monthavg_pct'),(5,'CN5Y_monthend_pct','US5Y_monthavg_pct'),(10,'CN_10Y_pct','US_10Y_pct')]:
        arch[f'CN{t}_end']=base[cn]; arch[f'US{t}_avg']=base[us]
    arch['US10_end']=pd.read_csv(root/'us10_end.csv').set_index('month').US10_end.reindex(idx)
    # Independent data provenance for 2026-09 macro values remains unverified; extended results are sensitivity only.
    arch.loc['2026-09','US5_avg']=4.80
    if partial:
        # Only the 18 complete historical end-China combinations. No imputation of missing Chinese monthly means.
        u=pd.read_csv(root/'us25_end_web_transcribed.csv').set_index('month')
        for t in (2,5): arch[f'US{t}_end']=u[f'US{t}_end'].reindex(idx)
        return data,arch,None,None
    d=pd.read_csv(daily,encoding='utf-8-sig'); d=d.rename(columns={'日期':'date'}); d['date']=pd.to_datetime(d.date,errors='raise'); assert not d.date.duplicated().any(); d=d.sort_values('date'); d['month']=d.date.dt.to_period('M').astype(str)
    cols=[f'{c}_{t}Y_pct' for c in ('CN','US') for t in TERMS]; d[cols]=d[cols].apply(pd.to_numeric,errors='raise');
    g=d.groupby('month'); counts=g[cols].count().reindex(idx); canon=pd.DataFrame(index=idx); canon.index.name='month'
    audit=[]
    for c,t in itertools.product(('CN','US'),TERMS):
        col=f'{c}_{t}Y_pct'; s=d.dropna(subset=[col]); groups=s.groupby('month'); first=groups.date.min().reindex(idx); last=groups.date.max().reindex(idx)
        canon[f'{c}{t}_avg']=groups[col].mean().reindex(idx); canon[f'{c}{t}_end']=groups[col].last().reindex(idx)
        for m in idx[:129]:
            n=int(counts.loc[m,col]) if pd.notna(counts.loc[m,col]) else 0
            if n<10 or first.loc[m].day>12 or (pd.Period(m).end_time.normalize()-last.loc[m]).days>12: raise ValueError(f'Incomplete daily series: {col} {m}: n={n} first={first.loc[m]} last={last.loc[m]}')
            audit.append([m,col,n,first.loc[m],last.loc[m]])
    if monthend:
        e=pd.read_csv(monthend,encoding='utf-8-sig').set_index('month')
        for c,t in itertools.product(('CN','US'),TERMS):
            err=(canon.loc[idx[:129],f'{c}{t}_end']-e[f'{c}_{t}Y_pct'].reindex(idx[:129])).abs()
            if err.isna().any() or err.max()>1e-7: raise ValueError(f'Daily and stored monthend mismatch {c}{t}: {err.max()}')
    # Preserve every historical base yield used by prior A/B/V1/V2; fill only previously unavailable columns.
    for col in canon:
        if col not in arch: arch[col]=canon[col]
        else: arch[col]=arch[col].combine_first(canon[col])
    assert arch.loc[idx[:129]].notna().all().all()
    return data,arch,canon,pd.DataFrame(audit,columns=['month','series','n','first','last'])

def cumulative(r): return 100*(np.prod(1+np.asarray(r)/100)-1)
def returns(p,y,threshold=0,cost=.1):
    w=(p>threshold).astype(int); change=np.abs(np.diff(np.r_[0,w])); return w,y*w-cost*change,change

def hac_mean(v):
    v=np.asarray(v); f=sm.OLS(v,np.ones((len(v),1))).fit(cov_type='HAC',cov_kwds={'maxlags':3}); return float(f.params[0]),float(f.bse[0]),float(f.pvalues[0])

def model_fit(data, x, name, end):
    y=data.y.to_numpy(float); x=np.asarray(x,float); months=np.asarray(data.index); target=np.where((months>=START)&(months<=end))[0]; rows=[]
    for m in target:
        t=m-2; hist=np.arange(1,t-1); assert hist[-1]+2<=t; assert np.isfinite(x[hist]).all() and np.isfinite(x[t]).all() and np.isfinite(y[hist+2]).all() and np.isfinite(y[m]);
        xx=sm.add_constant(x[hist],has_constant='add'); fit=sm.OLS(y[hist+2],xx).fit(cov_type='HAC',cov_kwds={'maxlags':3}); assert np.linalg.matrix_rank(xx)==xx.shape[1]
        pred=float(fit.params@np.r_[1,x[t]]); q=fit.params; pv=fit.pvalues; rows.append([name,months[t],months[m],len(hist),pred,y[m],float(np.mean(y[hist+2])),float(fit.rsquared),q[1] if x.shape[1]==3 else np.nan,pv[1] if x.shape[1]==3 else np.nan,q[0],q[-2],q[-1],q[1]*x[t,0] if x.shape[1]==3 else np.nan]);
    return pd.DataFrame(rows,columns=['model','signal_month','trade_month','train_n','pred','actual','mean_pred','train_r2','spread_beta','spread_p','const','fx_beta','usd_beta','spread_contrib'])

def summarise(p,fx, names):
    rows=[]; detail=[]; thresholds=[]; annual=[]; regime=[]; critical=[]; diag=[]
    for name in names:
        a=p[p.model==name].copy(); pred=a.pred.to_numpy(); y=a.actual.to_numpy(); n=len(y); f=fx.pred.to_numpy(); naive=a.mean_pred.to_numpy()
        w,r,ch=returns(pred,y); fw,fr,_=returns(f,y); nav=np.cumprod(1+r/100); a['position']=w; a['switch']=ch; a['strategy_return']=r; a['nav']=nav; a['index_nav']=np.cumprod(1+y/100); a['hit']=(pred>0)==(y>0); detail.append(a)
        alpha=sm.OLS(r,sm.add_constant(y)).fit(cov_type='HAC',cov_kwds={'maxlags':3}); d=r-y; mu,se,raw=hac_mean(d); md,sd,pd_=hac_mean(r-fr); em,se2,pe=hac_mean((y-naive)**2-(y-pred)**2); ec,sec,pc=hac_mean((y-f)**2-(y-pred)**2+(pred-f)**2)
        risk=.5*y; fit_half=hac_mean(r-risk); peak=np.maximum.accumulate(np.r_[1,nav])[1:]; vol=np.std(r,ddof=1)*np.sqrt(12); rmse=np.sqrt(np.mean((y-pred)**2)); rmsefx=np.sqrt(np.mean((y-f)**2)); hit=np.mean(a.hit)*100; basehit=np.mean((naive>0)==(y>0))*100
        # For one-sided advantage use asymptotic normal; retain two-sided alpha p matching prior reports.
        one=lambda m,s: float(norm.sf(m/s)) if s>0 else (1. if m<=0 else 0.)
        rows.append(dict(model=name,n=n,start=a.trade_month.iloc[0],end=a.trade_month.iloc[-1],cumulative=cumulative(r),index=cumulative(y),excess_pp=cumulative(r)-cumulative(y),cagr=100*(nav[-1]**(12/n)-1),vol=vol,max_dd=100*np.min(nav/peak-1),sharpe=np.mean(r)*12/vol if vol else np.nan,alpha_annual=12*alpha.params[0],alpha_p=alpha.pvalues[0],beta=alpha.params[1],hit=hit,mean_hit=basehit,fx_hit=np.mean((f>0)==(y>0))*100,rmse=rmse,mae=np.mean(abs(y-pred)),oos_r2=100*(1-np.mean((y-pred)**2)/np.mean((y-naive)**2)),fx_rmse=rmsefx,incremental_r2=100*(1-rmse**2/rmsefx**2),mean_excess_month=mu,excess_se=se,excess_p_one=one(mu,se),vs_fx_mean=md,vs_fx_p_one=one(md,sd),mean_mse_p_one=one(em,se2),clark_west_p_one=one(ec,sec),exposure=100*np.mean(w),switches=int(sum(ch)),spread_beta_mean=a.spread_beta.mean(),spread_positive=int((a.spread_beta>0).sum()),spread_p_lt05=int((a.spread_p<.05).sum()),spread_p_lt10=int((a.spread_p<.10).sum()),near_zero_02=int((abs(pred)<.2).sum()),half_index=cumulative(risk),vs_half_p_one=one(fit_half[0],fit_half[1])))
        for th,c in itertools.product(THRESH,COSTS):
            _,ret,_=returns(pred,y,th,c); thresholds.append([name,th,c,cumulative(ret),cumulative(y),cumulative(ret)-cumulative(y)])
        for yr,sub in a.groupby(a.trade_month.str[:4]): annual.append([name,yr,len(sub),cumulative(sub.strategy_return),cumulative(sub.actual),100*sub.hit.mean()])
        for lo,hi in [('2021-03','2022-12'),('2023-01','2024-08'),('2024-09',a.trade_month.iloc[-1]),('2021-03','2023-12'),('2024-01',a.trade_month.iloc[-1])]:
            sub=a[a.trade_month.between(lo,hi)]; regime.append([name,lo,hi,len(sub),cumulative(sub.strategy_return),cumulative(sub.actual),100*sub.hit.mean()])
        # Log relative NAV attribution & leave-one-month-out diagnostic (not executable strategy).
        logd=np.log1p(r/100)-np.log1p(y/100); order=np.argsort(logd)[::-1]; total=logd.sum(); top=logd[order[:3]].sum();
        for k in order[:5]: critical.append([name,a.trade_month.iloc[k],pred[k],y[k],r[k],logd[k],cumulative(np.delete(r,k)),cumulative(np.delete(y,k))])
        diag.append([name,total,top,top/total if total>0 else np.nan,cumulative(np.delete(r,order[:3]))-cumulative(np.delete(y,order[:3]))])
    s=pd.DataFrame(rows); allp=pd.concat(detail,ignore_index=True)
    for col in ['alpha_p','excess_p_one','vs_fx_p_one','mean_mse_p_one','clark_west_p_one','vs_half_p_one']:
        s[col+'_holm']=multipletests(s[col].fillna(1),method='holm')[1]; s[col+'_bh']=multipletests(s[col].fillna(1),method='fdr_bh')[1]
    return s,allp,pd.DataFrame(thresholds,columns=['model','threshold','cost','cumulative','index','excess_pp']),pd.DataFrame(annual,columns=['model','year','n','cumulative','index','hit']),pd.DataFrame(regime,columns=['model','start','end','n','cumulative','index','hit']),pd.DataFrame(critical,columns=['model','month','pred','actual','strategy','log_excess','strategy_excluded','index_excluded']),pd.DataFrame(diag,columns=['model','log_excess','top3_log_excess','top3_share','excess_without_top3_pp'])

def joint_bootstrap(detail,fx,names,blocks=(3,6,12),reps=9999):
    ret=detail.pivot(index='trade_month',columns='model',values='strategy_return')[names].to_numpy(); y=detail[detail.model==names[0]].actual.to_numpy(); fp=fx.pred.to_numpy(); _,fr,_=returns(fp,y); rng=np.random.default_rng(20261209); rows=[]; n=len(y)
    # White-style max mean statistic; circular moving blocks, joint draws preserve cross-model dependence. Center each null series at 0.
    for bench,b in [('index',y),('fx_only',fr),('half_index',.5*y)]:
        d=ret-b[:,None]; mu=d.mean(axis=0); centered=d-mu
        for L in blocks:
            idx=(rng.integers(0,n,size=(reps,int(np.ceil(n/L)),1))+np.arange(L)[None,None,:])%n; idx=idx.reshape(reps,-1)[:,:n]; boot=np.empty(reps)
            for i in range(0,reps,250): boot[i:i+250]=centered[idx[i:i+250]].mean(axis=1).max(axis=1)
            globalp=(1+np.sum(boot>=mu.max()))/(reps+1)
            for j,name in enumerate(names): rows.append([bench,L,reps,name,mu[j],globalp,(1+np.sum(boot>=mu[j]))/(reps+1)])
    return pd.DataFrame(rows,columns=['benchmark','block','reps','model','mean_monthly_excess','global_max_p','max_adjusted_p'])

def run_case(data,rates,end,out,partial):
    out.mkdir(parents=True,exist_ok=True); need=data.index<=str(pd.Period(end)-2); fx=np.column_stack([100*np.log(data.fx).diff(),100*np.log(data.usd).diff()]); fxp=model_fit(data,fx,'FX_ONLY',end)
    models=[]; preds=[]
    for c,cm,u,um in itertools.product(TERMS,METHODS,TERMS,METHODS):
        cc=f'CN{c}_{cm}'; uu=f'US{u}_{um}'; name=cc+'-'+uu
        if cc not in rates or uu not in rates or rates.loc[need,[cc,uu]].isna().any().any():
            if not partial: raise ValueError(f'missing required {name}')
            continue
        spread=(rates[cc]-rates[uu]).diff().to_numpy(); x=np.column_stack((spread,fx)); preds.append(model_fit(data,x,name,end)); models.append(name)
    assert len(models)==(18 if partial else 36),(len(models),models)
    p=pd.concat(preds,ignore_index=True); s,detail,thresholds,annual,regime,crit,diag=summarise(p,fxp,models); boot=joint_bootstrap(detail,fxp,models)
    s=s.merge(boot[(boot.benchmark=='index')&(boot.block==6)][['model','max_adjusted_p','global_max_p']],on='model'); s=s.sort_values('cumulative',ascending=False); s['rank']=np.arange(1,len(s)+1)
    for name,df in [('metrics',s),('monthly',detail),('thresholds_costs',thresholds),('annual',annual),('regimes',regime),('critical_months',crit),('concentration',diag),('joint_block_bootstrap',boot),('fx_only',fxp)]: df.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
    f=fxp.pred.to_numpy(); y=fxp.actual.to_numpy(); _,fr,_=returns(f,y); yidx=cumulative(y); s2=s.set_index('model');
    # Evaluate prior-period winner in later period, without retroactively changing earlier trades. Exploratory split, not untouched OOS.
    pre=regime[(regime.start=='2021-03')&(regime.end=='2023-12')].sort_values('cumulative',ascending=False); winner=pre.iloc[0].model; after=regime[(regime.start=='2024-01')&(regime.model==winner)].iloc[0];
    # Group-level summaries (not individual tests) and full correlation matrix.
    g=s.copy(); g[['cn','us']]=g.model.str.split('-',expand=True); g['cn_term']=g.cn.str.extract(r'(\d+)').astype(int); g['us_term']=g.us.str.extract(r'(\d+)').astype(int); g['cn_agg']=g.cn.str.split('_').str[-1];g['us_agg']=g.us.str.split('_').str[-1]; g['matched_tenor']=g.cn_term==g.us_term
    grouped=[]
    for col in ['cn_term','us_term','cn_agg','us_agg','matched_tenor','cn','us']:
        for key,v in g.groupby(col): grouped.append([col,key,len(v),v.cumulative.mean(),v.cumulative.median(),(v.excess_pp>0).sum(),v.alpha_annual.mean(),v.hit.mean(),(v.alpha_p_holm<.05).sum()])
    pd.DataFrame(grouped,columns=['group','key','models','mean_cumulative','median_cumulative','beat_index_n','mean_alpha','mean_hit','holm_alpha_pass_n']).to_csv(out/'groups.csv',index=False,encoding='utf-8-sig'); detail.pivot(index='trade_month',columns='model',values='pred').corr().to_csv(out/'prediction_correlation.csv',encoding='utf-8-sig');
    metrics={'n_models':len(s),'period':[START,end],'n_months':len(y),'benchmark_return':yidx,'fx_only_return':cumulative(fr),'fx_only_hit':100*np.mean((f>0)==(y>0)),'index_up_hit':100*np.mean(y>0),'beat_index_n':int((s.excess_pp>0).sum()),'positive_n':int((s.cumulative>0).sum()),'median_return':float(s.cumulative.median()),'raw_alpha_pass':int((s.alpha_p<.05).sum()),'holm_alpha_pass':int((s.alpha_p_holm<.05).sum()),'bh_alpha_pass':int((s.alpha_p_bh<.05).sum()),'holm_cw_pass':int((s.clark_west_p_one_holm<.05).sum()),'global_index_p_block6':float(boot[(boot.benchmark=='index')&(boot.block==6)].global_max_p.iloc[0]),'global_fx_p_block6':float(boot[(boot.benchmark=='fx_only')&(boot.block==6)].global_max_p.iloc[0]),'pre2024_winner':winner,'pre2024_return':float(pre.iloc[0].cumulative),'post2023_return':float(after.cumulative),'post2023_index':float(after['index'])}
    (out/'summary.json').write_text(json.dumps(metrics,indent=2),encoding='utf8'); print(out, json.dumps(metrics,ensure_ascii=False)); return s,detail

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=P,required=True);ap.add_argument('--daily',type=P);ap.add_argument('--monthend',type=P);ap.add_argument('--out',type=P,required=True);ap.add_argument('--partial',action='store_true'); a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data,archive,canon,audit=load_inputs(a.inputs,a.daily,a.monthend,a.partial)
    data.join(archive).to_csv(a.out/'archive_preserving_monthly_inputs.csv',encoding='utf-8-sig');
    if audit is not None: audit.to_csv(a.out/'daily_coverage.csv',index=False); data.join(canon).to_csv(a.out/'uniform_daily_aggregated_inputs.csv',encoding='utf-8-sig'); (archive-canon).to_csv(a.out/'archived_minus_uniform_yield_levels.csv',encoding='utf-8-sig')
    # Primary period 66 months exactly comparable with all existing experiments. Oct adds two archived realized months. Nov requires September rates.
    s,p=run_case(data,archive,PRIMARY,a.out/'primary_66m',a.partial)
    old=pd.read_csv(a.inputs/'old_predictions.csv'); oldmap={'A':'CN2_end-US2_avg','B':'CN5_end-US5_avg','V1':'CN10_end-US10_avg'}
    checks=[]
    for oldname,newname in oldmap.items():
        o=old[(old.model==oldname)&(old.trade_month<=PRIMARY)]; v=p[p.model==newname]; j=o.merge(v,on='trade_month'); diff=np.abs(j.predicted_pct-j.pred); assert len(j)==66 and diff.max()<1e-8,(oldname,len(j),diff.max()); checks.append([oldname,newname,len(j),diff.max(),(j.stock_weight!=j.position).sum()])
    v=s[s.model=='CN10_end-US10_end'].iloc[0]; assert abs(v.cumulative-11.85168950478488)<1e-6
    pd.DataFrame(checks,columns=['old','new','n','max_abs_pred_diff','position_diff']).to_csv(a.out/'baseline_reproduction.csv',index=False)
    run_case(data,archive,'2026-10' if a.partial else '2026-11',a.out/('extended_68m' if a.partial else 'extended_69m'),a.partial)
    if not a.partial: run_case(data,canon,PRIMARY,a.out/'uniform_daily_66m',False)
    metadata={'partial':a.partial,'method':'OLS expanding, t+2 single month; 0 threshold; 0.1 percentage point per position switch; cash 0; HAC lags=3. Primary archive-preserving 66m; extended 68/69m not independent. Uniform daily sensitivity only. No contemporaneous vintage audit. All inference exploratory, Holm/BH only current family, not all earlier models. Bootstrap centered joint circular blocks, global max mean active return not alpha test.','input_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in list(a.inputs.glob('*.csv'))+([a.daily,a.monthend] if not a.partial else []) if f is not None},'extension_note':'September fx/usd and September-November index observations copied from earlier research archive/reconstruction, not independently verified in this run. No synthetic data used for empirical output.'}
    (a.out/'PROVENANCE.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
if __name__=='__main__': main()
