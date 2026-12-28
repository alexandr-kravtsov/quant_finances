"""Regime discovery and conditional CatBoost: fixed W/H & policy, same events.
Development-only by default. No orders; optional locked final holdout in notebook 03.
"""
from pathlib import Path
import hashlib, json, pickle, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from . import mark7_data as data
from . import research_setup as setup
from . import mark7_regimes as reg
from . import mark7_execution as ex
from .mark7_selection import write_json, ledger_files, robust_fold_score, select_barriers

VARIANTS=['A_original','B_no_regime','C_improved_global','D_hard_no_fallback','E_hard_fallback','F_soft_mixture']

def read_strategy(root,ticker):
    m,p=setup.strategy6(root,ticker)
    policy=dict(mode=m['policy'],params=m['policy_params'],scale=float(m['signal_scale']),stop_bps=0.,take_bps=0.)
    return m,policy,p

def load_trusted_bundle(meta,path):
    import sklearn,catboost
    p=path.parent/meta['model_file']; b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=meta['model_sha256']: raise ValueError('Mark 6.4 model hash mismatch')
    for key,v in [('sklearn',sklearn.__version__),('catboost',catboost.__version__),('numpy',np.__version__),('pandas',pd.__version__)]:
        if meta['versions'].get(key)!=v: raise RuntimeError(f'{key}: {v}, bundle requires {meta["versions"].get(key)}; use original environment')
    obj=pickle.loads(b) # trusted user's own local artifact only
    assert list(obj['feature_order'])==meta['feature_order'] and list(obj['classifier'].classes_)==[0,1,2]
    return obj

def original_periods(root,ticker,d):
    cov=pd.read_csv(setup.folder6(root,ticker)/'coverage.csv'); period=np.full(len(d),'new_development',object)
    for r in cov.itertuples(): period[d.day.between(r.start,r.end).to_numpy()]='research_history' if r.period=='test' else r.period
    return period,cov

def baseline_replay(root,ticker,d,raw,dest):
    """Original frozen export, ONLY original observed dates, never called independent Test."""
    dest=Path(dest); dest.mkdir(exist_ok=True,parents=True)
    write_json(dest/'baseline_status.json',dict(verified=False,reason='Проверка не завершена'))
    m,policy,path=read_strategy(root,ticker)
    out=setup.folder6(root,ticker); core=data.load_core(root)
    periods,cov=original_periods(root,ticker,d)
    if list(cov.period)!=['train','validation_a','validation_b','test'] or any(
        b<=a for a,b in zip(cov.end,cov.start.iloc[1:])):
        raise RuntimeError('Некорректные периоды Mark 6.4')
    # Воспроизводим ВСЮ прежнюю выборку отдельно от входа исследования.
    # Более поздние строки не передаются в обучение, выбор вариантов или графики Mark 7.
    w,h=m['window_trades'],m['horizon_seconds']
    p=out/'local_forecasts.parquet'
    if p.is_file():
        f=pd.read_parquet(p)
        if not (f.ticker.eq(ticker)&f.run_id.eq(m['run_id'])).all():
            raise RuntimeError('Прогнозы другого тикера или запуска Mark 6.4')
        f=f[f.window.eq(w)&f.h.eq(h)].copy()
        compare='stored_forecasts'
        if (out/'daily_equity.csv').is_file():
            daily=pd.read_csv(out/'daily_equity.csv')
            ref=daily[(daily.configuration=='best') & (daily.cost==m['research_roundtrip_bps']) &
                      (daily.max_entry_wait==m['max_entry_wait_seconds'])]
            calendar={r.period: sorted(ref[ref.period.eq(r.period)].day.tolist()) for r in cov.itertuples()}
        else:
            folder=out/'checkpoints'/m['run_id']/'raw'
            observed_days=sorted(p.stem[len(ticker)+1:] for p in folder.glob(f'{ticker}_*.npz'))
            calendar={r.period:[d for d in observed_days if r.start<=d<=r.end] for r in cov.itertuples()}
    else:
        if m.get('metadata_only'):
            raise FileNotFoundError('Нужны local_forecasts.parquet или полный экспорт Mark 6.4')
        obj=load_trusted_bundle(m,path)
        historical=data.load_raw(root,ticker,last_day=cov.end.max())
        dd=data.build_base(historical,ticker)
        dd['period']=original_periods(root,ticker,dd)[0]
        dd=dd[dd.period.ne('new_development')].copy()
        z=data.scale_data(dd,historical,w,h)
        X,names=data.feature_matrix(dd,z,obj)
        if names!=m['feature_order']: raise RuntimeError('Состав признаков изменился')
        pp,mu=data.predict_pair((obj['classifier'],obj['regressor']),X)
        f=data.forecast(dd,pp,mu,w,h,m['run_id']); f['period']=dd.period.to_numpy()
        compare='reconstructed_export'
        calendar={r.period:[x for x in sorted(historical) if r.start<=x<=r.end] for r in cov.itertuples()}
    f['period']=f.period.replace({'test':'research_history'})
    if f.empty or not f.ts.is_unique or len(f)!=cov.decision_events.sum():
        raise RuntimeError(f"Mark 6.4 — ожидается {cov.decision_events.sum()} уникальных событий, получено {len(f)}")
    if not raw or not len(d): raise RuntimeError('Пустой вход Mark 7')
    # Текущий префикс должен совпасть с исходным, включая дни без сделок стратегии.
    boundary=max(raw)
    expected={day for days in calendar.values() for day in days if day<=boundary}
    observed={day for day in raw if cov.start.min()<=day<=min(boundary,cov.end.max())}
    if expected!=observed:
        raise RuntimeError(f'Календарь Mark 7 отличается от Mark 6.4. Даты {sorted(expected^observed)[:10]}')
    left=d.loc[periods!='new_development'].sort_values('ts').reset_index(drop=True)
    right=f[f.day.le(boundary)].sort_values('ts').reset_index(drop=True)
    if not len(left) or len(left)!=len(right):
        raise RuntimeError(f'Общая история до {boundary} — событий Mark 7 {len(left)}, Mark 6.4 {len(right)}')
    for col in ['ts','entry_ts','eod_at','eod_ts','price','entry_price','eod_price','eod_index','eod_rule','eod_contract']:
        a,b=left[col],right[col]
        same=(np.allclose(a,b,rtol=1e-8,atol=1e-8,equal_nan=True) if col in ('price','entry_price','eod_price')
              else (a.eq(b) | (a.isna() & b.isna())).fillna(False).all())
        if not same: raise RuntimeError(f'Mark 6.4 и 7 расходятся в {col} на общей истории')
    old=pd.read_csv(out/'metrics.csv'); rows=[]
    for row in cov.itertuples():
        label='research_history' if row.period=='test' else row.period; part=f[f.period.eq(label)]; dates=calendar[row.period]
        if (len(set(dates))!=len(dates) or len(dates)!=row.observed_days or len(part)!=row.decision_events
                or not set(part.day)<=set(dates) or not dates or (dates[0],dates[-1])!=(row.start,row.end)):
            raise RuntimeError(f'{row.period} — дней {len(dates)}/{row.observed_days}, событий {len(part)}/{row.decision_events}. Проверьте {out}')
        p=ex.prepare_with_signals(core,part,m['max_entry_wait_seconds']); r,_=ex.score_policy(core,p,policy,m['research_roundtrip_bps'],dates)
        q=old[(old.trial.eq(json.loads((out/'manifest.json').read_text())['selected_trial']))&old.period.eq(row.period)&old.cost.eq(m['research_roundtrip_bps'])&old.max_entry_wait.eq(m['max_entry_wait_seconds'])]
        exact=len(q)==1 and np.isclose(q.iloc[0].total_return,r['total_return'],atol=5e-6) and q.iloc[0].fills==r['fills'] and q.iloc[0].episodes==r['episodes']
        rows.append(dict(period=label,source=compare,exact_metrics_match=bool(exact),**r))
    R=pd.DataFrame(rows); R.to_csv(dest/'frozen_baseline.csv',index=False)
    if not R.exact_metrics_match.all(): raise RuntimeError('Baseline mismatch: inspect frozen_baseline.csv before interpreting improvements')
    write_json(dest/'baseline_status.json',dict(verified=True,ticker=ticker,run_id=m['run_id'],
               baseline_end=cov.end.max(),development_last_day=boundary,overlap_events=len(left),source=compare))
    return R

def discovery(root,ticker,d,raw,days,dest,ks=(3,4,5),threads=4,seed=13,hmm_rows=60000,hmm_iters=12,*,switch=None,halves=(15,30,60,120,300)):
    if 60 not in halves or len(set(halves))!=len(halves) or min(halves)<=0: raise ValueError("Для сверки включите 60 в список уникальных положительных периодов")
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); meta,policy,_=read_strategy(root,ticker); periods,cov=original_periods(root,ticker,d)
    train_days=[x for x in days if x<=str(cov.loc[cov.period.eq('train'),'end'].iloc[0])]
    if not train_days: raise RuntimeError('No original Train')
    # Audit original EWMA, optional exact cluster parity on original train-fitted checkpoint.
    if max(days)<str(cov.loc[cov.period.eq('train'),'end'].iloc[0]):
        raise RuntimeError('Для сверки недостаточно исходных дней обучения')
    # Номера кластеров имеют смысл только для той же обучающей выборки и того же seed.
    seed6=meta.get('preprocessing',{}).get('seed')
    if seed6 is None:
        cfg=setup.folder6(root,ticker)/'checkpoints'/meta['run_id']/'config.json'
        seed6=json.loads(cfg.read_text(encoding='utf-8')).get('seed',seed)
    mask=d.day.isin(train_days); cl=data.fit_clusters(d,mask,seed6,threads); k,b=data.cluster_predict(d,cl)
    old_parity='checkpoint unavailable'
    try:
        _,_,_,old,_,_,_=data.load_old(root,ticker); paired=d[['ts','regime','smooth60']].merge(old[['ts','regime','smooth60','kmeans','dbscan']],on='ts',suffixes=('_new','_old')); z=pd.DataFrame(dict(ts=d.ts,k_new=k,b_new=b)); paired=paired.merge(z,on='ts')
        old_parity=dict(matched=len(paired),expected=int(old.day.isin(days).sum()),seed_mark6=seed6,regime_match=float((paired.regime_new==paired.regime_old).mean()),ewma_match=float((paired.smooth60_new==paired.smooth60_old).mean()),kmeans_match=float((paired.k_new==paired.kmeans).mean()),dbscan_match=float((paired.b_new==paired.dbscan).mean()))
    except (FileNotFoundError,RuntimeError) as e: old_parity=str(e)
    model=reg.fit_regime_model(d,train_days,ks,hmm_rows,seed,threads,hmm_iters,**(switch or {})); table=reg.regime_table(d,model,halves); table['kmeans']=k; table['dbscan']=b; table['period']=periods
    assert np.array_equal(table.ewma_60.to_numpy(),d.smooth60.to_numpy()),'Original EWMA mismatch'
    methods=['raw',*[f'ewma_{v}' for v in halves],'hysteresis_60','kmeans','dbscan','hmm','hmm_hysteresis']
    ep,summary,trans=reg.describe_regimes(table,methods); ep.to_csv(dest/'regime_episodes.csv',index=False); summary.to_csv(dest/'switches_by_day.csv',index=False); trans.to_csv(dest/'transitions_by_day.csv',index=False)
    table.to_parquet(dest/'regimes.parquet',index=False)
    # Within-model occupancy stability across chronological periods, no label renaming by returns.
    stats=[]; drift=[]; dist=[]; z=data.scale_data(d,raw,meta['window_trades'],meta['horizon_seconds']); table['future_bps']=z.r.to_numpy()
    for method in methods:
        states=sorted(table[method].unique()); train=table[table.period.eq('train')][method].value_counts(normalize=True).reindex(states,fill_value=0).to_numpy()
        for period,g in table.groupby('period',sort=False):
            v=g[method].value_counts(normalize=True).reindex(states,fill_value=0).to_numpy(); drift.append(dict(method=method,period=period,js_distance=float(jensenshannon(train,v))))
            for st,q in g.groupby(method):
                x=q.future_bps.dropna(); stats.append(dict(method=method,period=period,state=int(st),events=len(q),share=len(q)/len(g),mean_tfi=q.tfi_25.mean(),mean_activity=q.activity_25.mean(),mean_impact=q.impact_25.mean(),mean_persistence=q.persistence_25.mean(),absorption_share=q.absorption.mean(),mean_realized_vol_bps=d.loc[q.index,'vol_25'].mean()))
                dist.append(dict(method=method,period=period,state=int(st),n_labels=len(x),mean_bps=x.mean(),std_bps=x.std(),q10=x.quantile(.1),median=x.median(),q90=x.quantile(.9),p_up=(x>=data.LABEL_BPS).mean(),p_down=(x<=-data.LABEL_BPS).mean()))
    pd.DataFrame(stats).to_csv(dest/'state_profiles.csv',index=False); pd.DataFrame(drift).to_csv(dest/'occupancy_drift.csv',index=False); pd.DataFrame(dist).to_csv(dest/'conditional_returns.csv',index=False)
    delays=[]
    for rawname,smoothname in [('raw','ewma_60'),('raw','hysteresis_60'),('hmm','hmm_hysteresis')]:
        for day,g in table.groupby('day',sort=False):
            a=g[rawname].to_numpy(); b_=g[smoothname].to_numpy(); t=g.ts.to_numpy(); starts=np.flatnonzero(np.r_[True,a[1:]!=a[:-1]])
            for i,j in zip(starts,np.r_[starts[1:],len(g)]):
                if i==0: continue
                matches=np.flatnonzero(b_[i:j]==a[i]); delay=(pd.Timestamp(t[i+matches[0]])-pd.Timestamp(t[i])).total_seconds() if len(matches) else np.nan
                delays.append(dict(reference=rawname,method=smoothname,day=day,reference_state=int(a[i]),delay_sec=delay,matched=bool(len(matches)),reference_start=pd.Timestamp(t[i]),reference_end=pd.Timestamp(t[j-1])))
    delay_df=pd.DataFrame(delays); delay_df.to_csv(dest/'switch_delay_proxy.csv',index=False)
    # Show concrete long delay/missed examples, selected by delay diagnostic, never PnL.
    candidates=delay_df[delay_df.method.eq('hysteresis_60')].copy()
    if len(candidates):
        candidates['rank_delay']=candidates.delay_sec.fillna(np.inf); examples=candidates.sort_values('rank_delay',ascending=False).head(3)
        fig,axes=plt.subplots(len(examples),1,figsize=(14,3.8*len(examples)),squeeze=False)
        for ax,rec in zip(axes[:,0],examples.itertuples()):
            q=table[table.day.eq(rec.day)&table.ts.between(rec.reference_start-pd.Timedelta(seconds=60),rec.reference_end+pd.Timedelta(seconds=60))]
            ax.plot(q.ts.dt.tz_convert('Europe/Moscow'),q.price,color='black',lw=1); ax.axvline(rec.reference_start.tz_convert('Europe/Moscow'),color='gray',ls='--'); a2=ax.twinx(); a2.step(q.ts.dt.tz_convert('Europe/Moscow'),q.raw,where='post',alpha=.5,label='raw'); a2.step(q.ts.dt.tz_convert('Europe/Moscow'),q.hysteresis_60,where='post',label='hysteresis'); a2.legend(loc='upper right'); ax.set_title(f'{rec.day}: {"delay "+str(rec.delay_sec)+"s" if rec.matched else "no agreement within raw segment"}')
        fig.tight_layout(); fig.savefig(dest/'switch_examples.png',dpi=150); plt.close(fig)
    # Full observed sessions, selected by chronological midpoint, NOT PnL.
    for period,g in table.groupby('period',sort=False):
        dates=sorted(g.day.unique()); day=dates[len(dates)//2]; q=g[g.day.eq(day)]
        plot_day(q,dest/f'{period}_{day}.png')
    fig,ax=plt.subplots(figsize=(11,4)); p=summary.groupby('method').switches_per_hour.median().reindex(methods); ax.bar(p.index,p); ax.tick_params(axis='x',rotation=40); ax.set_ylabel('Median switches / observed hour'); fig.tight_layout(); fig.savefig(dest/'switch_frequency.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5)); p=ep.groupby('method').duration_sec.median().reindex(methods); axes[0].bar(p.index,p); axes[0].tick_params(axis='x',rotation=45); axes[0].set_ylabel('Median duration, sec (incl. censored)'); tt=trans[trans.method.eq('hmm_hysteresis')].groupby(['from','to'])['count'].sum().unstack(fill_value=0); tt=tt.div(tt.sum(1),axis=0); im=axes[1].imshow(tt,aspect='auto',vmin=0,vmax=1); axes[1].set_xticks(range(len(tt.columns)),tt.columns); axes[1].set_yticks(range(len(tt.index)),tt.index); axes[1].set_title('HMM transitions per decision'); fig.colorbar(im,ax=axes[1]); fig.tight_layout(); fig.savefig(dest/'durations_transitions.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for name in ['raw','ewma_60','hysteresis_60','hmm','hmm_hysteresis']:
        v=np.sort(ep.loc[ep.method.eq(name)&~ep.right_censored,'duration_sec'].to_numpy());
        if len(v): ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=name)
    ax.set_xscale('symlog',linthresh=1); ax.set(xlabel='Completed state duration, seconds',ylabel='Empirical CDF',title='Duration distributions (right-censored sessions excluded)'); ax.legend(); fig.tight_layout(); fig.savefig(dest/'duration_distributions.png',dpi=150); plt.close(fig)
    write_json(dest/'manifest.json',dict(ticker=ticker,original_parity=old_parity,train_days=train_days,hmm_fit_days=model['fit_days'],hmm_bic=model['bic_table'],hmm_states=model['hmm']['k'],holdout_used=False,delay_definition='agreement with unsmoothed reference before next reference change, NOT true latent regime delay'))
    return table,summary,model

def plot_day(q,path):
    # Color spans begin at causal detection timestamp, no backdating. Full observed tape day.
    fig,ax=plt.subplots(6,1,figsize=(17,14),sharex=True,gridspec_kw={'height_ratios':[2,2,2,2,1.4,1.4]})
    t=q.ts.dt.tz_convert('Europe/Moscow'); cmap=plt.get_cmap('tab10')
    for axis,method in zip(ax[:4],['raw','ewma_60','hysteresis_60','hmm_hysteresis']):
        v=q[method].to_numpy(); ids=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]]); ends=np.r_[ids[1:],len(q)-1]
        for i,j in zip(ids,ends): axis.axvspan(t.iloc[i],t.iloc[j],color='gray' if v[i]<0 else cmap(int(v[i])%10),alpha=.18,lw=0)
        axis.plot(t,q.price,lw=.8,color='black'); axis.set_ylabel(method)
    ax[4].plot(t,q.tfi_25,lw=.7,label='TFI'); ax2=ax[4].twinx(); ax2.plot(t,q.activity_25,color='gray',alpha=.5,lw=.6); ax[4].set_ylabel('TFI'); ax2.set_ylabel('Trades/s')
    for c in [c for c in q.columns if c.startswith('hmm_p')]: ax[5].plot(t,q[c],label=c,lw=.8)
    ax[5].legend(ncol=5); ax[5].set_ylabel('Filtered probability'); ax[5].set_xlabel('MSK'); fig.suptitle(str(q.day.iloc[0])+' | full observed session, arbitrary state IDs'); fig.tight_layout(); fig.savefig(path,dpi=140); plt.close(fig)


def fit_family(d,raw,w,h,train_days,next_start,threads=4,seed=13,ks=(3,4,5),hmm_rows=60000,hmm_iters=12,min_expert=5000,min_class=50,clf_params=None,reg_params=None,switch=None,cluster=None):
    z=data.scale_data(d,raw,w,h); r=z.r.to_numpy(float); tr=data.purged_mask(d,z,train_days,next_start)
    # No label fitting or preprocessing fit on validation days.
    cl=data.fit_clusters(d,d.day.isin(train_days),seed,threads,**(cluster or {})); rm=reg.fit_regime_model(d,train_days,ks,hmm_rows,seed,threads,hmm_iters,**(switch or {})); p,hard,hs=reg.regime_predictions(d,rm); ext=reg.extra_features(d,p,hs)
    xa,na=data.feature_matrix(d,z,cl); xb,nb=data.feature_matrix(d,z,regime=False); xc,nc=data.feature_matrix(d,z,cl,extra=ext)
    fit=lambda X,m: data.fit_pair(X,r,m,threads,seed,clf_params,reg_params)
    pairs={'A_original':fit(xa,tr),'B_no_regime':fit(xb,tr),'C_improved_global':fit(xc,tr)}; experts={}; counts={}; y=data.class_labels(r)
    for k in range(p.shape[1]):
        mask=tr&(hs==k); count=np.bincount(y[mask],minlength=3); counts[k]=count.tolist()
        if mask.sum()>=min_expert and count.min()>=min_class: experts[k]=fit(xc,mask)
    prior=(np.bincount(y[tr],minlength=3)+1)/(tr.sum()+3)
    bundle=dict(clusters=cl,regime_model=rm,pairs=pairs,experts=experts,feature_names={'A_original':na,'B_no_regime':nb,'C_improved_global':nc},prior=prior,expert_class_counts=counts,w=w,h=h)
    return bundle,z,(xa,xb,xc,p,hs),tr

def family_matrices(d,raw,bundle):
    z=data.scale_data(d,raw,bundle['w'],bundle['h']); cl=bundle['clusters']; rm=bundle['regime_model']; p,_,hs=reg.regime_predictions(d,rm); ext=reg.extra_features(d,p,hs)
    xa,na=data.feature_matrix(d,z,cl); xb,nb=data.feature_matrix(d,z,regime=False); xc,nc=data.feature_matrix(d,z,cl,extra=ext)
    assert bundle['feature_names']=={'A_original':na,'B_no_regime':nb,'C_improved_global':nc}
    return z,(xa,xb,xc,p,hs)

def family_predict(bundle,mats,mask):
    xa,xb,xc,p,hs=mats; mask=np.asarray(mask,bool); xa,xb,xc,p,hs=xa[mask],xb[mask],xc[mask],p[mask],hs[mask]
    pairs=bundle['pairs']; out={k:data.predict_pair(pairs[k],X) for k,X in zip(VARIANTS[:3],(xa,xb,xc))}
    pc,mc=out['C_improved_global']; hard_p=np.tile([0.,1.,0.],(len(xc),1)); hard_m=np.zeros(len(xc)); ep=pc.copy(); em=mc.copy(); fp=np.zeros_like(pc); fm=np.zeros_like(mc)
    for k in range(p.shape[1]):
        if k in bundle['experts']:
            pk,mk=data.predict_pair(bundle['experts'][k],xc); sel=hs==k; hard_p[sel]=pk[sel]; hard_m[sel]=mk[sel]; ep[sel]=pk[sel]; em[sel]=mk[sel]
        else: pk,mk=pc,mc
        fp+=p[:,k,None]*pk; fm+=p[:,k]*mk
    out['D_hard_no_fallback']=(hard_p,hard_m); out['E_hard_fallback']=(ep,em); out['F_soft_mixture']=(fp,fm)
    for v,(a,b) in out.items(): assert np.allclose(a.sum(1),1) and np.isfinite(a).all() and np.isfinite(b).all()
    return out,hs,p

def conditional_experiment(root,ticker,d,raw,folds,dest,threads=4,seed=13,ks=(3,4,5),hmm_rows=60000,hmm_iters=12,min_expert=5000,min_class=50,cost=6.,clf_params=None,reg_params=None,retune=False,policy_trials=12,min_fills=20,min_days=3,switch=None,cluster=None,space=None):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); core=data.load_core(root); meta,policy,_=read_strategy(root,ticker); w,h=meta['window_trades'],meta['horizon_seconds']
    if len(folds)<2: raise ValueError('Need >=2 validation blocks, do not compensate with trials')
    rows=[]; daily=[]; counts=[]; states=[]; cutoff_rows=[]; economic_states=[]
    for fi,fold in enumerate(folds):
        print(f'Conditional fold {fi+1}/{len(folds)}',flush=True)
        b,z,mats,tr=fit_family(d,raw,w,h,fold['train'],fold['validation_a'][0],threads,seed,ks,hmm_rows,hmm_iters,min_expert,min_class,clf_params,reg_params,switch,cluster)
        counts.append(dict(fold=fi,k=b['regime_model']['hmm']['k'],class_counts=b['expert_class_counts'],trained_experts=sorted(b['experts']),train_n=int(tr.sum())))
        A=d.day.isin(fold['validation_a']).to_numpy(); B=d.day.isin(fold['validation_b']).to_numpy(); ap,_,_=family_predict(b,mats,A); bp,hs,p=family_predict(b,mats,B)
        for variant in VARIANTS:
            pp,mu=ap[variant]; af=data.forecast(d.loc[A],pp,mu,w,h,f'fold{fi}'); pp,mu=bp[variant]; bf=data.forecast(d.loc[B],pp,mu,w,h,f'fold{fi}'); pa=ex.prepare_with_signals(core,af); pb=ex.prepare_with_signals(core,bf)
            policies=[('frozen',policy)]
            if retune:
                pol,_=ex.choose_policy(core,pa,fold['validation_a'],cost,policy_trials,seed,min_fills,min_days,space=space); policies.append(('retuned_A',pol))
            for phase,pol in policies:
                for period,f,pr,mask,probs,means in [('validation_a',af,pa,A,*ap[variant]),('validation_b',bf,pb,B,*bp[variant])]:
                    r,dr=ex.score_policy(core,pr,pol,cost,fold[period],keep_daily=True); pm=data.prediction_metrics(z.r.to_numpy()[mask],probs,means,b['prior'])
                    rows.append(dict(fold=fi,variant=variant,phase=phase,period=period,w=w,h=h,start=fold[period][0],end=fold[period][-1],policy=json.dumps(pol),**pm,**r))
                    if dr is not None: daily.append(dr.assign(fold=fi,variant=variant,phase=phase,period=period))
                # Repeat exit resolution from the underlying tape for reconciliation.
                cf,cd=ex.cutoff_forecasts(bf,raw)
                if not cf.empty:
                    cr,_=ex.score_policy(core,ex.prepare_with_signals(core,cf),pol,cost,fold['validation_b']); cutoff_rows.append(dict(fold=fi,variant=variant,phase=phase,**cr))
                # Per-fill and episode ledgers for B; verified against the execution engine.
                r,ff,ee,xx=ex.ledger(core,bf,pol['mode'],pol['params'],pol['scale'],cost,5.,fold['validation_b'],pol.get('stop_bps',0.),pol.get('take_bps',0.))
                # Attribute episode PnL to causal state at the OPENING decision, not to hindsight state at exit.
                state_lookup=pd.Series(hs,index=bf.ts)
                if len(ff): ff['signal_regime']=ff.signal_ts.map(state_lookup).fillna(-1).astype(int)
                if len(ee):
                    opens=ff.loc[(ff.qty_after!=0)&((ff.qty_before==0)|(ff.qty_before*ff.qty_after<0)),['ts','signal_ts','signal_regime']].rename(columns={'ts':'entry_ts','signal_ts':'entry_signal_ts','signal_regime':'entry_regime'})
                    ee=ee.merge(opens,on='entry_ts',how='left',validate='one_to_one'); assert ee.entry_regime.notna().all()
                    for state,g in ee.groupby('entry_regime'):
                        economic_states.append(dict(fold=fi,variant=variant,phase=phase,entry_regime=int(state),episodes=len(g),net_pnl=g.net.sum(),win_rate=(g.net>0).mean(),median_duration_sec=g.duration_sec.median()))
                for tab,kind in [(ff,'fills'),(ee,'episodes')]:
                    tab=tab.assign(fold=fi,variant=variant,phase=phase); tab.to_csv(dest/f'fold{fi}_{variant}_{phase}_{kind}.csv',index=False)
                for k in sorted(set(hs)):
                    mask=hs==k; truth=z.r.to_numpy()[B][mask]; probs,means=bp[variant]; pm=data.prediction_metrics(truth,probs[mask],means[mask],b['prior']); states.append(dict(fold=fi,variant=variant,state=int(k),events=int(mask.sum()),**pm))
        # Save one fitted bundle per fold for reproducibility, no repeated training to inspect.
        bundlepath=dest/f'fold{fi}_family.pkl'; bundlepath.write_bytes(pickle.dumps(b,protocol=pickle.HIGHEST_PROTOCOL))
    M=pd.DataFrame(rows); M.to_csv(dest/'conditional_metrics.csv',index=False); pd.concat(daily,ignore_index=True).to_csv(dest/'conditional_daily.csv',index=False); pd.DataFrame(states).to_csv(dest/'per_regime_prediction.csv',index=False); pd.DataFrame(economic_states).to_csv(dest/'per_regime_episodes.csv',index=False); write_json(dest/'expert_coverage.json',counts); pd.DataFrame(cutoff_rows).to_csv(dest/'exit_reconciliation.csv',index=False)
    S=[]
    for (v,phase),g in M[M.period.eq('validation_b')].groupby(['variant','phase']):
        rr=g.to_dict('records'); score=robust_fold_score(rr,min_fills,min_days); S.append(dict(variant=v,phase=phase,robust_score=score,median_return=g.total_return.median(),worst_return=g.total_return.min(),positive_folds=int((g.total_return>0).sum()),folds=len(g),mean_logloss=g.logloss.mean(),mean_mae=g.mae.mean()))
    S=pd.DataFrame(S).sort_values('robust_score',ascending=False); S.to_csv(dest/'comparison.csv',index=False); valid=S[S.robust_score.notna()&S.robust_score.gt(0)]; winner=None if valid.empty else valid.iloc[0].to_dict()
    # Stage-one primary: only compare FROZEN policy variants; retune diagnostic if enabled.
    primary=valid[valid.phase.eq('frozen')]; winner=None if primary.empty else primary.iloc[0].to_dict()
    write_json(dest/'selection.json',dict(session_contract=data.clock.contract(),ticker=ticker,mark='7',w=w,h=h,policy=policy,winner=winner,development_only=True,development_raw_hash=data.raw_fingerprint(raw),development_last_day=max(raw),folds=folds,live_trading_approved=False))
    if winner is not None:
        v=winner['variant']; needed=[v] if v in VARIANTS[:3] else ['C_improved_global']; compact=dict(clusters=b['clusters'],regime_model=b['regime_model'],pairs={k:b['pairs'][k] for k in needed},experts=b['experts'] if v in VARIANTS[3:] else {},feature_names=b['feature_names'],w=w,h=h)
        data.export_research_bundle(dest/'candidate_bundle',ticker,compact,w,h,policy,v,'conditional_last_fold',folds[-1]['train'][-1],dict(fold=len(folds)-1,model_selection='all development B blocks',independent=False),cost)
    fig,ax=plt.subplots(figsize=(12,5)); q=M[M.period.eq('validation_b')&M.phase.eq('frozen')]; pivot=q.pivot(index='fold',columns='variant',values='total_return')*100; pivot.plot(kind='bar',ax=ax); ax.axhline(0,color='black',lw=.8); ax.set_ylabel('Net return, %'); ax.set_title('Identical validation B blocks and frozen policy'); fig.tight_layout(); fig.savefig(dest/'fold_comparison.png',dpi=150); plt.close(fig)
    return M,S

def final_holdout(root,ticker,development_end,holdout_start,holdout_end,last_seen_date,selection_path,kind,attested=False,threads=4,seed=13,policy_days=5,policy_trials=12,min_fills=20,min_days=3,ks=(3,4,5),hmm_rows=60000,hmm_iters=12,min_expert=5000,min_class=50,cost=6.,cutoff_23=False):
    """One locked holdout per ticker, explicit fresh-history attestation. Not run by default.
    No search or selection based on holdout. Any execution assumption change is a new research project.
    """
    if data.clock.mode() in data.clock.MODES:
        raise RuntimeError('Выход по предпоследней сделке известен задним числом. Независимый финальный тест отключён.')
    if not attested: raise RuntimeError('Explicitly attest no holdout date has been inspected or used for any selection')
    if not (last_seen_date<holdout_start and development_end<holdout_start<=holdout_end): raise ValueError('Holdout must start after ALL viewed dates and development end')
    selection_path=Path(selection_path); selection=json.loads(selection_path.read_text(encoding='utf-8')); assert selection['ticker']==ticker and selection['development_only']
    data.clock.require(selection,selection_path)
    if kind=='regime':
        winner=selection['winner']
        if winner is None: raise RuntimeError('FLAT preferred; no active candidate to confirm')
        w,h=selection['w'],selection['h']; variant=winner['variant']; policy=selection['policy']
    elif kind=='robust':
        winner=selection['selected']
        if winner is None: raise RuntimeError('FLAT preferred; no active candidate to confirm')
        w,h=winner['window'],winner['horizon']; variant=winner['variant']; policy=None
    else: raise ValueError('kind must be robust or regime')
    dest=Path(root)/'research/tradeflow/mark_7/outputs'/ticker/'final_holdout'; dest.mkdir(parents=True,exist_ok=True)
    if (dest/'completed.json').exists(): raise RuntimeError('Final holdout already scored; do not choose a new winner on it')
    lock=dict(session_contract=data.clock.contract(),ticker=ticker,selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),kind=kind,variant=variant,w=w,h=h,development_end=development_end,holdout_start=holdout_start,holdout_end=holdout_end,last_seen_date=last_seen_date,seed=seed,threads=threads,policy_days=policy_days,policy_trials=policy_trials,min_fills=min_fills,min_days=min_days,ks=list(ks),hmm_rows=hmm_rows,hmm_iters=hmm_iters,min_expert=min_expert,min_class=min_class,cost=cost,cutoff_23=cutoff_23,attested=True,live_trading_approved=False)
    # Lock exact candidate and execution assumptions BEFORE loading holdout data.
    lp=dest/'lock.json'
    if lp.exists():
        if json.loads(lp.read_text(encoding='utf-8'))!=lock: raise RuntimeError('Existing holdout lock differs; changing candidate after inspection is forbidden')
    else:
        with lp.open('x',encoding='utf-8') as f: json.dump(lock,f,ensure_ascii=False,indent=2)
    core=data.load_core(root); d,raw,days=data.development(root,ticker,development_end)
    if len(days)<15: raise RuntimeError('Insufficient development history')
    if selection.get('development_raw_hash')!=data.raw_fingerprint(raw): raise RuntimeError('Development raw data changed since selection; do not score holdout')
    if kind=='regime':
        bundle,z,mats,tr=fit_family(d,raw,w,h,days,holdout_start,threads,seed,ks,hmm_rows,hmm_iters,min_expert,min_class)
    else:
        train=days[:-policy_days]; a_days=days[-policy_days:]; z=data.scale_data(d,raw,w,h); r=z.r.to_numpy(float); tr=data.purged_mask(d,z,train,a_days[0]); cl=data.fit_clusters(d,d.day.isin(train),seed,threads); X,names=data.feature_matrix(d,z,cl); pair=data.fit_pair(X,r,tr,threads,seed); mask=d.day.isin(a_days).to_numpy(); pp,mu=data.predict_pair(pair,X[mask]); f=data.forecast(d.loc[mask],pp,mu,w,h,'final_calibration'); p=ex.prepare_with_signals(core,f); policy,_=ex.choose_policy(core,p,a_days,cost,policy_trials,seed,min_fills,min_days)
        if variant=='sl_tp': policy,_=select_barriers(core,p,a_days,policy,cost,min_fills,min_days)
        bundle=dict(pair=pair,clusters=cl,feature_names=names,w=w,h=h)
    # Serialize selected research model BEFORE opening holdout. Compact two-file bundle.
    export=dest/'bundle'; export.mkdir(exist_ok=True)
    if kind=='regime':
        # Save necessary preprocessing and selected model(s), not the entire family.
        needed=[variant] if variant in VARIANTS[:3] else ['C_improved_global']
        payload_obj=dict(clusters=bundle['clusters'],regime_model=bundle['regime_model'],pairs={k:bundle['pairs'][k] for k in needed},experts=bundle['experts'] if variant in VARIANTS[3:] else {},feature_names=bundle['feature_names'],w=w,h=h)
    else: payload_obj=bundle
    payload=pickle.dumps(payload_obj,protocol=pickle.HIGHEST_PROTOCOL); model_path=export/f'{ticker}_model.pkl'; model_path.write_bytes(payload)
    import catboost,sklearn
    write_json(export/f'{ticker}_strategy.json',dict(schema_version=2,mark='7',ticker=ticker,kind=kind,variant=variant,window_trades=w,horizon_seconds=h,policy=policy['mode'],policy_params=policy['params'],signal_scale=policy['scale'],stop_bps=policy['stop_bps'],take_bps=policy['take_bps'],feature_order=payload_obj['feature_names'],class_ids=[0,1,2],label_bps=data.LABEL_BPS,decision_step_seconds=data.STEP,max_entry_wait_seconds=data.MAX_ENTRY_WAIT,max_exit_wait_seconds=data.MAX_EXIT_WAIT,timezone='Europe/Moscow',research_roundtrip_bps=cost,required_live_cutoff='23:00',historical_cutoff=data.clock.setting(),session_contract=data.clock.contract(),model_file=model_path.name,model_sha256=hashlib.sha256(payload).hexdigest(),versions=dict(python=platform.python_version(),catboost=catboost.__version__,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),live_trading_approved=False,notes='Research only; schema 2 not supported by Mark 6 live executor. Streaming parity, true execution/fees/cutoff required.'))
    # Now open new history; fit objects above do not change.
    allraw=data.load_raw(root,ticker,last_day=holdout_end); dd=data.build_base(allraw,ticker); hold=[x for x in sorted(allraw) if holdout_start<=x<=holdout_end]
    if len(hold)<5: raise RuntimeError('Less than five observed holdout days: collect more before scoring')
    mask=dd.day.isin(hold).to_numpy(); assert mask.any()
    if kind=='regime':
        zz,mm=family_matrices(dd,allraw,bundle); preds,_,_=family_predict(bundle,mm,mask); pp,mu=preds[variant]
    else:
        zz=data.scale_data(dd,allraw,w,h); X,names=data.feature_matrix(dd,zz,bundle['clusters']); assert names==bundle['feature_names']; pp,mu=data.predict_pair(bundle['pair'],X[mask])
    f=data.forecast(dd.loc[mask],pp,mu,w,h,'locked_holdout')
    if cutoff_23:
        f,cdiag=ex.cutoff_forecasts(f,allraw); cdiag.to_csv(dest/'cutoff_diagnostics.csv',index=False)
    if f.empty: raise RuntimeError('No eligible holdout decisions')
    r=ledger_files(core,f,policy,hold,dest,'final',cost); prep=ex.prepare_with_signals(core,f); _,daily=ex.score_policy(core,prep,policy,cost,hold,keep_daily=True); daily.to_csv(dest/'daily.csv',index=False); pd.DataFrame([r]).to_csv(dest/'metrics.csv',index=False)
    write_json(dest/'completed.json',dict(lock=lock,observed_days=len(hold),start=hold[0],end=hold[-1],total_return=r['total_return'],fills=r['fills'],episodes=r['episodes'],test_independence_user_attested=True,live_trading_approved=False))
    return pd.DataFrame([r])
