"""Research orchestration and artifact writers. No writes outside volatility/mark_2/results."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,roc_auc_score,brier_score_loss
from .data import COST,COSTS,PERIODS,output,fingerprint,raw_day
from .forecast import build_dataset,fit_forecasts,evaluate,build_day
from .replay import prepare_replay,run,assert_parity,meta_features,meta_prob,score,tick_excursions

TARGETS=(.30,.50,.70,.85,1.)
N_BOOT=1000
BLOCK=3

def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def check_fingerprint(b,path):
    if json.loads(Path(path).read_text(encoding='utf-8'))!=fingerprint(b): raise RuntimeError('Stale Mark 2 artifact: run notebook 02 again for exact frozen run.')

def plot_save(fig,p):
    fig.tight_layout(); fig.savefig(p,dpi=150,bbox_inches='tight'); plt.close(fig)

def economics(b):
    dest=output(b)/'01_economics'; dest.mkdir(exist_ok=True); rows=[]; all_e=[]; all_f=[]
    # All periods and combined Validation, original policy and exact cost contract.
    for period in (*PERIODS,'validation'):
        ctx=prepare_replay(b,period); m,d,f,e,ev=run(ctx,COST,detail=True); assert_parity(ctx,m,d,COST)
        if len(e):
            try:
                e=tick_excursions(b,f,e)
                sub=b['forecasts'][b['forecasts'].ts.isin(e.signal_ts)]; parts=[]
                for day,gg in sub.groupby('day'):
                    t,px,_,_=raw_day(b,day); parts.append(build_day(gg,t,px,b['cfg']['h'],b['cfg']['window'],b['meta']['decision_step_seconds'],b['wait'],b['meta']['max_exit_wait_seconds'])[['ts','past_clock_rv_1','past_event_rv_1','future_clock_rv']])
                if parts:
                    e=e.merge(pd.concat(parts).rename(columns={'ts':'signal_ts'}),on='signal_ts',how='left',validate='many_to_one'); e['past_sigma']=np.sqrt(e.past_clock_rv_1)
                    fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(e.past_sigma,e.net_bps_equity,s=15,alpha=.6); ax.axhline(0,color='gray'); ax.set(xlabel='Causal past H-clock sigma (bps)',ylabel='Net PnL (bps of equity)',title=f'{period}: episode vs entry volatility'); plot_save(fig,dest/f'{period}_vol_pnl.png')
            except FileNotFoundError as ex:
                print(f'{period}: tick MAE/MFE and historical RV unavailable: {ex}')
        rows.append(dict(period=period,**m)); d.to_csv(dest/f'{period}_daily.csv',index=False); f.to_csv(dest/f'{period}_fills.csv',index=False); e.to_csv(dest/f'{period}_episodes.csv',index=False)
        if period!='validation':
            if len(e): all_e.append(e.assign(period=period))
            if len(f): all_f.append(f.assign(period=period))
        if len(e):
            fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(e.duration_sec/60,e.gross_bps_equity,s=13,alpha=.6,label='gross'); ax.scatter(e.duration_sec/60,e.net_bps_equity,s=13,alpha=.6,label='net'); ax.axhline(0,color='gray'); ax.set(xlabel='Episode duration (min)',ylabel='PnL (bps of initial episode equity)',title=f'{b["ticker"]} {period}: duration vs economics'); ax.legend(); plot_save(fig,dest/f'{period}_duration_pnl.png')
            fig,ax=plt.subplots(figsize=(8,5)); ax.hist(e.gross_bps_equity,bins=40,alpha=.55,label='gross'); ax.hist(e.net_bps_equity,bins=40,alpha=.55,label='net'); ax.axvline(0,color='gray'); ax.legend(); ax.set(title=f'{period}: episode PnL distribution',xlabel='bps of entry equity'); plot_save(fig,dest/f'{period}_distribution.png')
        fig,ax=plt.subplots(figsize=(9,4)); ax.plot(pd.to_datetime(d.day),d.equity); ax.axhline(1e6,color='gray',ls='--'); ax.set(title=f'{period}: baseline equity',ylabel='RUB'); fig.autofmt_xdate(); plot_save(fig,dest/f'{period}_equity.png')
    S=pd.DataFrame(rows); S.to_csv(dest/'baseline_summary.csv',index=False)
    if all_f:
        f=pd.concat(all_f,ignore_index=True); f.groupby(['period','action']).agg(fills=('fee','size'),fees=('fee','sum'),turnover=('turnover','sum'),realized_gross=('realized_gross','sum'),net_cash_contribution=('net_cash_contribution','sum')).reset_index().to_csv(dest/'fill_actions.csv',index=False)
        f.groupby('period').at_or_after_23.sum().to_csv(dest/'after_23.csv')
    if all_e:
        e=pd.concat(all_e,ignore_index=True); e['cost_flip']=(e.gross>0)&(e.net<=0)
        e['duration_bucket']=pd.cut(e.duration_sec,[-1,15,60,300,900,3600,np.inf]); e['confidence_bucket']=pd.cut(e.confidence,[-1,.1,.25,.5,.75,1.00001]); e['mu_abs_bucket']=pd.cut(e.mu_bps.abs(),[-1,2,4,6,12,24,np.inf])
        if 'past_sigma' in e: e['past_vol_bucket']=pd.cut(e.past_sigma,[-1,2,4,8,16,32,np.inf])
        for col in ('side','reason','duration_bucket','confidence_bucket','mu_abs_bucket','past_vol_bucket','regime','kmeans','dbscan'):
            if col in e:
                g=e.groupby(['period',col],observed=True,dropna=False).agg(episodes=('net','size'),gross=('gross','sum'),net=('net','sum'),net_expectancy=('net','mean'),cost_flip=('cost_flip','sum'),duration_median=('duration_sec','median')).reset_index(); g.to_csv(dest/f'by_{col}.csv',index=False)
    save_json(dest/'provenance.json',fingerprint(b)); return S

def forecasting(b,threads=4):
    dest=output(b)/'02_forecasting'; dest.mkdir(exist_ok=True)
    z=build_dataset(b); z,models,cols,n=fit_forecasts(z,threads=threads); m,d=evaluate(z)
    # Store every forecast, including unresolved future labels, for exact eligible execution stream.
    z.to_parquet(dest/'forecasts.parquet',index=False); m.to_csv(dest/'forecast_metrics.csv',index=False); d.to_csv(dest/'forecast_daily_losses.csv',index=False)
    save_json(dest/'provenance.json',fingerprint(b)); save_json(dest/'training.json',dict(train_purged_rows=n,features=cols,fit_period='train',units='bps/bps²',cost_probability_roundtrip_bps=COST,h_seconds=b['cfg']['h']))
    import joblib
    joblib.dump(models,dest/'models.joblib',compress=3)
    # Test/validation plots are diagnostic only. Forecast model is fixed in advance.
    for period in PERIODS[1:]:
        g=z[z.period.eq(period)&z.target_end.notna()].copy(); sample=g.iloc[::max(1,len(g)//5000)]
        if len(g):
            fig,ax=plt.subplots(figsize=(13,4)); ax.plot(sample.ts,np.sqrt(sample.future_clock_rv),label='future realized clock sigma',alpha=.7); ax.plot(sample.ts,np.sqrt(sample.cb_clock_rv),label='CatBoost'); ax.plot(sample.ts,np.sqrt(sample.ewma_clock_rv),label='EWMA',alpha=.7); ax.set(ylabel='H-horizon sigma (bps)',title=f'{period} | forecasts aligned at decision ts'); ax.legend(); fig.autofmt_xdate(); plot_save(fig,dest/f'{period}_volatility.png')
            fig,ax=plt.subplots(figsize=(6,5)); q=g[['pred_rv','future_clock_rv']].dropna(); bins=pd.qcut(q.pred_rv.rank(method='first'),10,duplicates='drop'); a=q.groupby(bins,observed=True).mean(); ax.plot(a.pred_rv,a.future_clock_rv,'o-'); lim=max(a.max()); ax.plot([0,lim],[0,lim],'--'); ax.set(xlabel='Predicted variance (bps²)',ylabel='Mean realized variance (bps²)',title=f'{period}: decile calibration'); plot_save(fig,dest/f'{period}_calibration.png')
    # Enrich baseline episode diagnostic using causal sigma and future sigma only in analysis.
    econ=output(b)/'01_economics'
    for period in PERIODS:
        p=econ/f'{period}_episodes.csv'
        if not p.exists() or not p.stat().st_size>1: continue
        e=pd.read_csv(p); e=e.drop(columns=['future_clock_rv','past_clock_rv_1'],errors='ignore'); e['signal_ts']=pd.to_datetime(e.signal_ts,utc=True)
        zz=z[['ts','pred_rv','future_clock_rv','past_clock_rv_1']].rename(columns={'ts':'signal_ts'}); e=e.merge(zz,on='signal_ts',how='left',validate='many_to_one',suffixes=('','_forecast'))
        col='pred_rv_forecast' if 'pred_rv_forecast' in e else 'pred_rv'; e['pred_sigma']=np.sqrt(e[col]); e['realized_sigma']=np.sqrt(e.future_clock_rv); e.to_csv(dest/f'{period}_episodes_volatility.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(e.pred_sigma,e.net_bps_equity,s=15,alpha=.6); ax.axhline(0,color='gray'); ax.set(xlabel='Forecast sigma at entry (bps)',ylabel='Episode net PnL (bps of equity)',title=f'{period}: entry volatility vs episode economics'); plot_save(fig,dest/f'{period}_episode_vol_pnl.png')
        # Descriptive quantiles of realized outcomes; never used to set a gate.
        for x in ('pred_sigma','realized_sigma'):
            g=e.dropna(subset=[x]).copy()
            if len(g)>=3:
                g['bucket']=pd.qcut(g[x].rank(method='first'),3,labels=['low','mid','high']); g.groupby('bucket',observed=True).agg(episodes=('net','size'),gross_expectancy=('gross','mean'),net_expectancy=('net','mean')).to_csv(dest/f'{period}_episodes_by_{x}.csv')
    return m

def proposal_dataset(ctx,events,cost=6.):
    # Realized return is a label, never a kernel feature. State known at execution proxy.
    q=ctx['q']; mask=events.action.isin([1.,2.,3.]).to_numpy()&q.target_end.notna().to_numpy()
    ix=np.flatnonzero(mask); X=ctx['X']; rows=[]
    for i in ix:
        r=events.iloc[i]; x=X[i]; w=float(r.w_before); target=float(r.proposal); ret=float(q.future_ret_bps.iloc[i]); delta=target-w
        # Counterfactual: both alternatives held until same H and liquidated; difference in terminal closing fees included.
        incremental=delta*ret-cost/2*abs(delta)-cost/2*(abs(target)-abs(w))*(1+ret/1e4)
        a=meta_features(x,w,target,cost)
        if np.isfinite(a).all() and np.isfinite(incremental): rows.append(dict(i=int(i),ts=q.ts.iloc[i],target_end=q.target_end.iloc[i],day=q.day.iloc[i],w=w,proposal=target,incremental_bps=incremental,y=int(incremental>0),**{f'x{j}':v for j,v in enumerate(a)}))
    return pd.DataFrame(rows)

def train_meta(ctx,events,boundary):
    z=proposal_dataset(ctx,events); cols=[f'x{i}' for i in range(14)]
    if z.empty: return None,z,dict(status='not_enough_proposals',n=0)
    z=z[z.target_end<boundary].copy(); counts=z.y.value_counts()
    if len(z)<30 or len(counts)<2 or counts.min()<5: return None,z,dict(status='not_enough_proposals_or_classes',n=len(z),class_counts=counts.to_dict())
    sc=StandardScaler().fit(z[cols]); lr=LogisticRegression(C=.1,max_iter=1000,random_state=63).fit(sc.transform(z[cols]),z.y)
    # Fold standardized linear coefficients into Numba decision function.
    co=lr.coef_[0]/sc.scale_; coef=np.r_[lr.intercept_[0]-np.dot(co,sc.mean_),co]; z['meta_prob']=lr.predict_proba(sc.transform(z[cols]))[:,1]
    return coef,z,dict(status='fit_validation_a_oof_base',n=len(z),class_counts=counts.to_dict(),coef=coef.tolist())

def block_bootstrap(d,b,seed=63,n=N_BOOT,block=BLOCK):
    assert d.day.tolist()==b.day.tolist(); r=d['return'].to_numpy(); rb=b['return'].to_numpy(); net=d.net.to_numpy(); en=d.episodes.to_numpy(); bn=b.net.to_numpy(); be=b.episodes.to_numpy(); N=len(r)
    if N<3: return dict(ci_status='insufficient_days',bootstrap_days=N)
    rng=np.random.default_rng(seed); block=min(block,N); starts=rng.integers(0,N-block+1,(n,int(np.ceil(N/block)))); ix=(starts[:,:,None]+np.arange(block)).reshape(n,-1)[:,:N]
    dr=np.prod(1+r[ix],axis=1)-np.prod(1+rb[ix],axis=1); denom=en[ix].sum(1); denom_b=be[ix].sum(1)
    de=np.divide(net[ix].sum(1),denom,out=np.full(n,np.nan),where=denom>0)-np.divide(bn[ix].sum(1),denom_b,out=np.full(n,np.nan),where=denom_b>0)
    def ci(a):
        a=a[np.isfinite(a)]; return np.quantile(a,[.025,.975]).tolist() if len(a) else [np.nan,np.nan]
    lo,hi=ci(dr); elo,ehi=ci(de)
    return dict(ci_status='exploratory_short' if N<20 else 'block_bootstrap',bootstrap_days=N,block_days=block,incremental_return_ci_low=lo,incremental_return_ci_high=hi,incremental_expectancy_ci_low=elo,incremental_expectancy_ci_high=ehi)

def retention(m,base,e,be):
    out=dict(fill_retention=m['fills']/base['fills'] if base['fills'] else np.nan,episode_retention=m['episodes']/base['episodes'] if base['episodes'] else np.nan,turnover_retention=m['turnover_rub']/base['turnover_rub'] if base['turnover_rub'] else np.nan,incremental_return=m['total_return']-base['total_return'],incremental_pnl=m['net']-base['net'],saved_fees=base['fees']-m['fees'],saved_turnover=base['turnover_rub']-m['turnover_rub'])
    keys=set(zip(e.entry_ts,e.side)) if len(e) else set(); bk=set(zip(be.entry_ts,be.side)) if len(be) else set()
    out['matched_episodes']=len(keys&bk); out['unmatched_overlay_episodes']=len(keys-bk)
    for label,sign in [('winning',1),('losing',-1)]:
        g=be[be.net*sign>0] if len(be) else be; keep=sum((a,b) in keys for a,b in zip(g.entry_ts,g.side)) if len(g) else 0
        out[f'baseline_{label}_episodes']=len(g); out[f'retained_{label}_episodes']=keep; out[f'{label}_retention']=keep/len(g) if len(g) else np.nan
    return out

def pareto(df):
    a=df[['expectancy','total_return','drawdown','fill_retention']].to_numpy(float); valid=np.isfinite(a).all(1); keep=np.zeros(len(a),bool)
    for i in np.flatnonzero(valid): keep[i]=not np.any(valid & (a>=a[i]).all(1)&(a>a[i]).any(1))
    return keep

NAMES={0:'A_baseline',1:'B_volatility',2:'C_confidence',3:'D_joint',4:'E_cost_probability',5:'F_utility_margin',6:'G_vol_sizing',7:'H_meta'}

def filtering(b):
    dest=output(b)/'03_filtering'; dest.mkdir(exist_ok=True)
    fo=output(b)/'02_forecasting'; check_fingerprint(b,fo/'provenance.json'); z=pd.read_parquet(fo/'forecasts.parquet'); z.ts=pd.to_datetime(z.ts,utc=True); z.target_end=pd.to_datetime(z.target_end,utc=True)
    # Separate Train/Validation A/B/Test. No candidate uses Test for threshold selection.
    contexts={p:prepare_replay(b,p,z) for p in PERIODS[1:]}
    baseline={p:run(ctx,COST,detail=True) for p,ctx in contexts.items()}
    for p,(m,d,_,_,_) in baseline.items(): assert_parity(contexts[p],m,d,COST)
    a=contexts['validation_a']; ev=baseline['validation_a'][4]; boundary=contexts['validation_b']['q'].ts.min(); coef,meta_train,meta_info=train_meta(a,ev,boundary)
    meta_train.to_csv(dest/'meta_train_proposals.csv',index=False); save_json(dest/'meta_training.json',meta_info)
    ref=float(np.sqrt(a['q'].pred_rv.median())); assert np.isfinite(ref) and ref>0
    # Candidate cutoffs calibrated exclusively on Val A baseline proposal scores (not Test).
    idx=np.flatnonzero(ev.action.isin([1.,2.,3.]).to_numpy()); quantiles=[0,.10,.25,.40,.55,.70,.85,.95,.99]
    grid=[]
    for overlay in (1,2,3,4,5,6,7):
        if overlay==7 and coef is None: continue
        if overlay==6: cuts=[0.,.25,.5,1.,2.,4.]
        elif overlay==5 and a['mode']==5: cuts=[0.,1.,2.,4.,6.,8.,12.,16.,24.,32.]
        else:
            scores=np.array([score(a['X'][i],ev.w_before.iloc[i],ev.proposal.iloc[i],COST,overlay,coef if coef is not None else np.zeros(15),ref) for i in idx]); scores=scores[np.isfinite(scores)]
            if not len(scores): continue
            cuts=sorted(set([-1e30,*np.quantile(scores,quantiles).tolist(),float(np.max(scores)+max(1e-8,abs(np.max(scores))*1e-6))]))
        for cut in cuts: grid.append(dict(overlay=overlay,cut=float(cut),scope=7,deny=0,ref=ref))
    # All single overlays are evaluated first. No interaction beyond specified D.
    m0,d0,_,e0,_=baseline['validation_b']; rows=[]; configs={}
    def evaluate_candidate(cfg,label):
        m,d,_,e,_=run(contexts['validation_b'],COST,coef=coef,**cfg); row=dict(candidate=label,family=NAMES[cfg['overlay']],**cfg,**m,**retention(m,m0,e,e0)); rows.append(row); configs[label]=cfg
    for i,cfg in enumerate(grid): evaluate_candidate(cfg,f'v{i:03d}')
    val=pd.DataFrame(rows)
    if val.empty: raise RuntimeError('No overlay candidates: check Validation A coverage')
    # Select nearest achievable fill retention per family, then best Val B return, deterministic ties.
    selected=[]
    for family,g in val.groupby('family'):
        for r in TARGETS:
            q=g.assign(distance=(g.fill_retention-r).abs()).sort_values(['distance','total_return','candidate'],ascending=[True,False,True]); q=q[q.fill_retention.notna()]
            if len(q): selected.append(dict(family=family,requested_retention=r,candidate=q.iloc[0].candidate,validation_retention=q.iloc[0].fill_retention,retention_gap=q.iloc[0].distance))
    selections=pd.DataFrame(selected)
    # Predefined scope ablation: one Val B chosen E (nearest 70%), otherwise D. Same score, no additional tuning.
    anchor=selections[(selections.family=='E_cost_probability')&np.isclose(selections.requested_retention,.70)]
    if anchor.empty: anchor=selections[(selections.family=='D_joint')&np.isclose(selections.requested_retention,.70)]
    ablations=[]
    if len(anchor):
        base_cfg=configs[anchor.iloc[0].candidate]
        for name,scope,deny in [('entry_only',1,0),('increase_only',2,0),('reverse_only_hold',4,0),('all_reverse_close',7,1),('all_reverse_reduce_once',7,2)]:
            cfg=base_cfg|dict(scope=scope,deny=deny); label='scope_'+name; evaluate_candidate(cfg,label); ablations.append(label)
    val=pd.DataFrame(rows); val['pareto']=pareto(val); val.to_csv(dest/'validation_b_candidates.csv',index=False); selections.to_csv(dest/'selected_retention_targets.csv',index=False)
    chosen=list(dict.fromkeys(selections.candidate.tolist()+ablations)); cfgs={'A_baseline':dict(overlay=0,cut=0.,scope=7,deny=0,ref=ref),**{k:configs[k] for k in chosen}}
    save_json(dest/'frozen_overlays.json',dict(selection_period='validation_b',calibration_period='validation_a',cost_bps=COST,retention_metric='fills',configs=cfgs,meta=meta_info))
    results=[]; dailyframes=[]
    # Val B and Test, same frozen overlays at 0/2/4/6/8/12 bps. No threshold updates.
    for period in ('validation_b','test'):
        ctx=contexts[period]
        for cost in COSTS:
            bm,bd,bf,be,bev=run(ctx,cost,detail=True); assert_parity(ctx,bm,bd,cost,published=(cost==COST))
            for name,cfg in cfgs.items():
                if name=='A_baseline': m,d,f,e,ev=bm,bd,bf,be,bev
                else: m,d,f,e,ev=run(ctx,cost,coef=coef,detail=cost==COST,**cfg)
                r=retention(m,bm,e,be); ci=block_bootstrap(d,bd) if cost==COST else {}
                results.append(dict(period=period,cost=cost,candidate=name,family=NAMES[cfg['overlay']],**cfg,**m,**r,**ci)); dailyframes.append(d.assign(period=period,cost=cost,candidate=name))
                if cost==COST:
                    f.to_csv(dest/f'{period}_{name}_fills.csv',index=False); e.to_csv(dest/f'{period}_{name}_episodes.csv',index=False)
            if cost==COST and coef is not None:
                # Confusion matrix on all baseline proposals, not selectively on accepted trades.
                pp=proposal_dataset(ctx,bev,cost); cc=[f'x{i}' for i in range(14)]
                if len(pp):
                    logits=coef[0]+pp[cc].to_numpy()@coef[1:]; pp['meta_prob']=1/(1+np.exp(-np.clip(logits,-40,40))); pp.to_csv(dest/f'{period}_meta_proposals.csv',index=False)
                    cms=[]
                    for name,cfg in cfgs.items():
                        if cfg['overlay']!=7: continue
                        y=pp.y; pred=pp.meta_prob>=cfg['cut']; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); cms.append(dict(candidate=name,tn=tn,fp=fp,fn=fn,tp=tp,auc=roc_auc_score(y,pp.meta_prob) if y.nunique()==2 else np.nan,brier=brier_score_loss(y,pp.meta_prob)))
                    pd.DataFrame(cms).to_csv(dest/f'{period}_meta_confusion.csv',index=False)
    R=pd.DataFrame(results); R['pareto']=False
    for _,g in R.groupby(['period','cost']): R.loc[g.index,'pareto']=pareto(g)
    R.to_csv(dest/'strategy_comparison.csv',index=False); D=pd.concat(dailyframes,ignore_index=True); D.to_csv(dest/'daily_returns_equity.csv',index=False)
    for period in ('validation_b','test'):
        g=R[R.period.eq(period)&R.cost.eq(COST)]; fig,ax=plt.subplots(figsize=(9,6))
        for family,h in g.groupby('family'): ax.scatter(h.fill_retention,h.expectancy,label=family,s=35)
        ax.axhline(0,color='gray'); ax.set(xlabel='Fill retention vs baseline',ylabel='Net expectancy (RUB/episode)',title=f'{period}: expectancy / retention'); ax.legend(fontsize=7); plot_save(fig,dest/f'{period}_retention.png')
        fig,ax=plt.subplots(figsize=(9,6)); ax.scatter(g.fill_retention,g.total_return*100,c=g.pareto.astype(int)); ax.set(xlabel='Fill retention',ylabel='Net return (%)',title=f'{period}: Pareto candidates (1 = non-dominated)'); plot_save(fig,dest/f'{period}_pareto.png')
        fig,ax=plt.subplots(figsize=(12,5)); dd=D[D.period.eq(period)&D.cost.eq(COST)]
        # Show baseline + 70% targets chosen on validation, never select curves on Test.
        shown=['A_baseline']+selections.loc[np.isclose(selections.requested_retention,.70),'candidate'].tolist()
        for name,h in dd[dd.candidate.isin(shown)].groupby('candidate'):
            family=g.loc[g.candidate.eq(name),'family'].iloc[0]; ax.plot(pd.to_datetime(h.day),h.equity,label=f'{name} {family}')
        ax.legend(fontsize=7); ax.set(title=f'{period}: fixed 70% targets and baseline',ylabel='RUB'); fig.autofmt_xdate(); plot_save(fig,dest/f'{period}_equity.png')
        fig,ax=plt.subplots(figsize=(9,5));
        for name,h in dd[dd.candidate.isin(shown)].groupby('candidate'): ax.hist(h['return']*100,bins=15,alpha=.3,label=name)
        ax.legend(fontsize=7); ax.set(xlabel='Daily return (%)',title=f'{period}: daily distribution'); plot_save(fig,dest/f'{period}_daily_distribution.png')
    save_json(dest/'provenance.json',fingerprint(b)); return R
