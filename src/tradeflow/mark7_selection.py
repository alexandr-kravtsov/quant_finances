"""Historical checkpoint recovery, risk-sensitive diagnostics and expanding walk-forward."""
from pathlib import Path
import hashlib, json, sqlite3, shutil, time
import numpy as np
import pandas as pd
import optuna
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, CatBoostRegressor
from . import mark7_data as data
from . import mark7_execution as ex


def write_json(path,x):
    Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda y:y.item() if isinstance(y,np.generic) else str(y)),encoding='utf-8')

def policy_of(t):
    a=t.user_attrs
    return dict(mode=a['mode'],params=a['params'],scale=float(a['scale']),stop_bps=0.,take_bps=0.)

def read_trials(ck,out,dest,manifest):
    """Use a read-only SQLite snapshot. If absent, recover completed CSV rows (rounded)."""
    db=ck/'optuna.sqlite3'; rows=[]
    if db.exists():
        snap=dest/'source_optuna_snapshot.sqlite3'
        if snap.exists(): snap.unlink()
        with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(snap) as dst: src.backup(dst)
        study=optuna.load_study(study_name='single_ticker_scale',storage=f'sqlite:///{snap.as_posix()}')
        for t in study.trials:
            if t.state!=optuna.trial.TrialState.COMPLETE or 'mode' not in t.user_attrs: continue
            rows.append(dict(trial=t.number,w=int(t.params['window']),h=int(t.params['horizon']),objective=float(t.value),policy=policy_of(t),original_a=t.user_attrs.get('a'),original_b=t.user_attrs.get('b'),source='sqlite_exact'))
    else:
        csv=pd.read_csv(out/'scale_trials.csv'); csv=csv[csv.state.eq('COMPLETE')]
        for r in csv.itertuples():
            sel=next((x for x in manifest['scales'] if x['trial']==r.trial),None)
            rows.append(dict(trial=int(r.trial),w=int(r.window),h=int(r.h),objective=float(r.objective),policy=dict(mode=r.mode,params=json.loads(r.params),scale=float(sel['scale'] if sel else r.scale),stop_bps=0.,take_bps=0.),original_a={'total_return':r.a_total_return,'fills':r.a_fills,'episodes':r.a_episodes},original_b={'total_return':r.b_total_return,'fills':r.b_fills,'episodes':r.b_episodes},source='csv_rounded'))
    unique={}
    for r in rows:
        # Same W/H = identical stored classifier/regressor within this run. Keep first actual scale.
        unique.setdefault((r['w'],r['h']),r)
    return list(unique.values()),len(rows)

def load_pair(ck,w,h):
    p=ck/f'w{w}_h{h}'; a=p/'classifier.cbm'; b=p/'regressor.cbm'
    if not a.exists() or not b.exists(): raise FileNotFoundError(f'Missing exact models {p}')
    c=CatBoostClassifier(); c.load_model(str(a)); r=CatBoostRegressor(); r.load_model(str(b))
    if list(c.classes_)!=[0,1,2]: raise ValueError('Class order differs')
    return c,r

def old_forecast(d,raw,ck,row,run_id):
    z=data.scale_data(d,raw,row['w'],row['h']); tr=d.period.eq('train'); vocab=dict(stored_k=True,k_values=sorted(d.loc[tr,'kmeans'].unique()),db_values=sorted(set(d.loc[tr,'dbscan'].unique())|{-1}))
    X,names=data.feature_matrix(d,z,vocab); pair=load_pair(ck,row['w'],row['h'])
    assert len(pair[0].feature_names_)==len(names)==len(pair[1].feature_names_)
    pp,mu=data.predict_pair(pair,X); f=data.forecast(d,pp,mu,row['w'],row['h'],run_id); f['period']=d.period.to_numpy(); return f

def historical_robustness(g):
    scores=g.objective.to_numpy(float); med=np.median(scores); mad=np.median(abs(scores-med)); return float(med-.25*mad)

def pareto(tab,axes):
    """All axes oriented higher=better; keep ties; no implicit capital allocation."""
    x=tab[axes].to_numpy(float); good=np.isfinite(x).all(1); keep=np.zeros(len(x),bool)
    for i in np.flatnonzero(good): keep[i]=not np.any(good & np.all(x>=x[i],axis=1)&np.any(x>x[i],axis=1))
    return tab.loc[keep].copy()

def cost_summary(g):
    g=g.sort_values('cost'); costs=g.cost.to_numpy(float); r=g.total_return.to_numpy(float)
    cross=[]
    for i in range(len(r)-1):
        if np.sign(r[i])!=np.sign(r[i+1]): cross.append([float(costs[i]),float(costs[i+1])])
    pos=costs[r>0]; first_nonpos=next((float(c) for c,v in zip(costs,r) if v<=0),None)
    prefix=costs[(costs<first_nonpos)&(r>0)] if first_nonpos is not None else pos
    return dict(highest_positive_grid_bps=float(pos.max()) if len(pos) else np.nan,positive_from_zero_through_bps=float(prefix.max()) if len(prefix) and r[0]>0 else np.nan,first_nonpositive_grid_bps=first_nonpos,crossing_brackets=json.dumps(cross),nonmonotone=bool(np.any(np.diff(r)>1e-10)))

def policy_variations(policy):
    p=policy['params']; yield 'original',policy
    for k,v in p.items():
        if k=='step': vals=[.1,.25,.5,1.]
        elif k=='band': vals=[0.,.1,.25]
        elif k=='edge': vals=[max(0.,v-2),v+2]
        elif k=='risk': vals=[max(.01,v*.8),v*1.2]
        else: vals=[v*.8,v*1.2]
        for x in vals:
            if abs(x-v)>1e-10: yield f'{k}={x:.6g}',policy|dict(params=p|{k:float(x)})

def ledger_files(core,f,policy,dates,dest,prefix,cost=6.):
    r,ff,ee,xx=ex.ledger(core,f,policy['mode'],policy['params'],policy['scale'],cost,5.,dates,policy.get('stop_bps',0.),policy.get('take_bps',0.))
    ff.to_csv(dest/f'{prefix}_fills.csv',index=False); ee.to_csv(dest/f'{prefix}_episodes.csv',index=False)
    # Full exposure trace is large, stays local.
    xx.to_parquet(dest/f'{prefix}_exposure.parquet',index=False)
    return r

def recover_history(root,ticker,dest,costs=ex.COSTS,limit=None,shortlist_n=6):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); core=data.load_core(root)
    out,ck,m,d,raw,dates,cfg=data.load_old(root,ticker); rows,n_complete=read_trials(ck,out,dest,m)
    unique_total=len(rows)
    if limit is not None: rows=sorted(rows,key=lambda x:x['objective'],reverse=True)[:limit]
    if not rows: raise RuntimeError('No completed unique trials')
    metrics=[]; daily=[]; missing=[]; accepted={}; start=time.monotonic()
    for i,row in enumerate(rows):
        trial=row['trial']; policy=row['policy']
        try: f=old_forecast(d,raw,ck,row,m['run_id'])
        except FileNotFoundError as e: missing.append(dict(trial=trial,error=str(e))); continue
        trial_rows=[]; trial_daily=[]; mismatch=False
        for period in data.PERIODS:
            label='research_history' if period=='test' else period
            prep=ex.prepare_with_signals(core,f[f.period.eq(period)],m['max_entry_wait'])
            for cost in costs:
                r,dr=ex.score_policy(core,prep,policy,cost,dates[period],keep_daily=True)
                if cost==cfg['cost'] and period in ('validation_a','validation_b'):
                    old=row['original_a' if period=='validation_a' else 'original_b']; tol=1e-8 if row['source']=='sqlite_exact' else 5e-6
                    if old is not None and (not np.isclose(r['total_return'],old['total_return'],atol=tol,rtol=tol) or r['fills']!=old['fills'] or r['episodes']!=old['episodes']): mismatch=True
                trial_rows.append(dict(trial=trial,window=row['w'],horizon=row['h'],period=label,cost=cost,source=row['source'],mode=policy['mode'],**r))
                if dr is not None: trial_daily.append(dr.assign(trial=trial,period=label,cost=cost))
        if mismatch:
            missing.append(dict(trial=trial,error='A/B replay mismatch; excluded')); continue
        metrics.extend(trial_rows); daily.extend(trial_daily); accepted[trial]=row
        if (i+1)%10==0 or i+1==len(rows): print(f'Historical {i+1}/{len(rows)} | verified {len(accepted)} | {(time.monotonic()-start)/60:.1f} min',flush=True)
    pd.DataFrame(missing,columns=['trial','error']).to_csv(dest/'recovery_missing.csv',index=False)
    if not accepted: raise RuntimeError('No verified recoverable trial; see recovery_missing.csv')
    M=pd.DataFrame(metrics); M.to_csv(dest/'historical_metrics.csv',index=False); Daily=pd.concat(daily,ignore_index=True); Daily.to_parquet(dest/'historical_daily.parquet',index=False)
    stability=[]
    for trial,g in M[M.cost.eq(cfg['cost'])&M.period.ne('train')].groupby('trial'):
        row=accepted[trial]; w,h=row['w'],row['h']; st=dict(trial=int(trial),window=w,horizon=h,robust_score=historical_robustness(g),median_return=g.total_return.median(),worst_return=g.total_return.min(),worst_drawdown=g.drawdown.min(),neg_turnover=-g.turnover.mean(),min_episodes=g.episodes.min(),positive_blocks=int((g.total_return>0).sum()),old_objective=row['objective'])
        dr=Daily[Daily.trial.eq(trial)&Daily.cost.eq(cfg['cost'])&Daily.period.ne('train')]['return']; st.update(positive_day_share=float((dr>0).mean()),worst_day=float(dr.min()),daily_std=float(dr.std(ddof=1))); stability.append(st)
    S=pd.DataFrame(stability); S['neighbor_count']=0; S['neighbor_positive_share']=np.nan; S['neighbor_median_score']=np.nan
    for i,r in S.iterrows():
        near=S[(S.trial!=r.trial)&(abs(S.window-r.window)<=100)&(abs(S.horizon-r.horizon)<=60)]
        S.loc[i,['neighbor_count','neighbor_positive_share','neighbor_median_score']]=[len(near),(near.robust_score>0).mean() if len(near) else np.nan,near.robust_score.median() if len(near) else np.nan]
    S=S.sort_values('robust_score',ascending=False); S.to_csv(dest/'stability.csv',index=False); pareto(S,['median_return','worst_drawdown','robust_score','neg_turnover','min_episodes']).to_csv(dest/'pareto.csv',index=False)
    cs=[]
    for (trial,period),g in M.groupby(['trial','period']):
        base=g[g.cost.eq(cfg['cost'])]; ref=base.iloc[0] if len(base) else None; be=20000*ref.gross/(1e6*ref.turnover) if ref is not None and ref.gross>0 and ref.turnover>0 else np.nan
        cs.append(dict(trial=trial,period=period,fixed_quantity_path_break_even_rt_bps=be,**cost_summary(g)))
    pd.DataFrame(cs).to_csv(dest/'break_even_grid.csv',index=False)
    # Shortlist selection uses old Test ONLY as development/research history. Never final holdout.
    shortlist=S.head(shortlist_n).trial.astype(int).tolist(); anchor=m.get('selected_trial'); selected=accepted.get(anchor)
    if selected and anchor not in shortlist: shortlist.append(anchor)
    sens=[]; neighbor_rows=[]; es=[]; cache={}
    for trial in shortlist:
        row=accepted[trial]; f=old_forecast(d,raw,ck,row,m['run_id']); cache[trial]=f
        for period in data.PERIODS:
            label='research_history' if period=='test' else period; part=f[f.period.eq(period)]; prep=ex.prepare_with_signals(core,part,m['max_entry_wait'])
            for variant,policy in policy_variations(row['policy']):
                r,_=ex.score_policy(core,prep,policy,cfg['cost'],dates[period]); sens.append(dict(trial=trial,period=label,variant=variant,**r))
            if trial==shortlist[0]: ledger_files(core,part,row['policy'],dates[period],dest,f'best_research_{label}',cfg['cost'])
        # W/H local sensitivity with frozen policy, limited to already stored neighbors.
        if trial==shortlist[0]:
            near=S[(S.trial!=trial)&(abs(S.window-row['w'])<=100)&(abs(S.horizon-row['h'])<=60)].copy(); near['dist']=abs(near.window-row['w'])/100+abs(near.horizon-row['h'])/60
            for u in near.sort_values('dist').head(8).itertuples():
                nf=old_forecast(d,raw,ck,accepted[u.trial],m['run_id'])
                for period in ['validation_a','validation_b','test']:
                    p=ex.prepare_with_signals(core,nf[nf.period.eq(period)],m['max_entry_wait']); r,_=ex.score_policy(core,p,row['policy'],cfg['cost'],dates[period]); neighbor_rows.append(dict(anchor_trial=trial,neighbor_trial=u.trial,window=u.window,horizon=u.horizon,period='research_history' if period=='test' else period,**r))
    pd.DataFrame(sens).to_csv(dest/'policy_sensitivity.csv',index=False); pd.DataFrame(neighbor_rows).to_csv(dest/'frozen_policy_neighbors.csv',index=False)
    # Ensemble only on equal target horizon: avoid averaging probabilities of different events.
    ens_candidates=None
    for h,g in S[S.robust_score.gt(0)].groupby('horizon'):
        if len(g)>=2:
            ids=g.head(3).trial.astype(int).tolist(); score=g.head(3).robust_score.mean()
            if ens_candidates is None or score>ens_candidates[0]: ens_candidates=(score,ids)
    if ens_candidates:
        ids=ens_candidates[1]; fs=[cache.get(i) if i in cache else old_forecast(d,raw,ck,accepted[i],m['run_id']) for i in ids]; cols=['p_down','p_flat','p_up','mu_bps']; f=fs[0].copy()
        for g in fs[1:]: assert g.ts.equals(f.ts) and g.h.equals(f.h)
        f[cols]=np.mean([g[cols].to_numpy() for g in fs],axis=0); policy=accepted[ids[0]]['policy'].copy(); pa=ex.prepare_with_signals(core,f[f.period.eq('validation_a')],m['max_entry_wait']); policy['scale']=max(pa[1]['signal_q90'],1e-9)
        for period in data.PERIODS:
            p=ex.prepare_with_signals(core,f[f.period.eq(period)],m['max_entry_wait'])
            for c in costs:
                r,_=ex.score_policy(core,p,policy,c,dates[period]); es.append(dict(trials=json.dumps(ids),period='research_history' if period=='test' else period,cost=c,**r))
        pd.DataFrame(es).to_csv(dest/'ensemble.csv',index=False)
    else: write_json(dest/'ensemble_status.json',dict(status='No two suitable same-horizon candidates; do not average different target probabilities'))
    fig,axes=plt.subplots(1,2,figsize=(14,5)); g=M[M.cost.eq(cfg['cost'])];
    for i,period in enumerate(['train','validation_a','validation_b','research_history']):
        vals=g.loc[g.period.eq(period),'total_return'].to_numpy()*100; axes[0].boxplot(vals,positions=[i],widths=.6,showfliers=False)
    axes[0].set_xticks(range(4),['Train IS','A','B','Research history']); axes[0].axhline(0,color='gray',lw=.8); axes[0].set_ylabel('Net return, %'); axes[0].set_title('All verified unique configurations')
    sc=axes[1].scatter(S.window,S.horizon,c=S.robust_score,cmap='RdYlGn',s=30); axes[1].set(xlabel='Window, trades',ylabel='Horizon, seconds',title='Historical robustness (not OOS)'); fig.colorbar(sc,ax=axes[1]); fig.tight_layout(); fig.savefig(dest/'historical_selection.png',dpi=150); plt.close(fig)
    write_json(dest/'historical_manifest.json',dict(run_id=m['run_id'],ticker=ticker,complete_trials=n_complete,unique_trials=unique_total,evaluated_unique=len(rows),verified=len(accepted),missing_or_mismatched=len(missing),history_is_independent=False,source='exact local checkpoints; CSV fallback rounded',shortlist=[accepted[t] for t in shortlist]))
    return M,S


def select_barriers(core,prep,dates,policy,cost,min_fills,min_days,stops=(0,20,40,80,160),takes=(0,20,40,80,160,320)):
    """Keep the selected policy FIXED, tune only two protective thresholds on A."""
    if policy['mode']=='flat': return policy,ex.score_policy(core,prep,policy,cost,dates)[0]
    best=None
    for sl in stops:
        for tp in takes:
            p=policy|dict(stop_bps=sl,take_bps=tp); r,_=ex.score_policy(core,prep,p,cost,dates)
            if ex.eligible(r,min_fills,min_days) and r['total_return']>0 and (best is None or r['objective']>best[0]): best=(r['objective'],p,r)
    if best is None: return policy,ex.score_policy(core,prep,policy,cost,dates)[0]
    return best[1],best[2]

def robust_fold_score(rows,min_fills,min_days):
    if not rows or any(not ex.eligible(r,min_fills,min_days) for r in rows): return None
    a=np.asarray([r['objective'] for r in rows]); med=np.median(a); return float(med-.25*np.median(abs(a-med)))

def walk_forward_search(root,ticker,d,raw,days,folds,dest,seed_scales=(),trials=24,policy_trials=12,threads=4,seed=13,min_fills=20,min_days=3,cost=6.,clf_params=None,reg_params=None,
                        window=(25,2000,5),horizon=(15,1200,5),stops=(0,20,40,80,160),takes=(0,20,40,80,160,320),cluster=None,space=None):
    for axis in (window,horizon):
        if len(axis)!=3 or not all(type(v)==int and v>0 for v in axis) or axis[1]<axis[0] or (axis[1]-axis[0])%axis[2]:
            raise ValueError("Проверьте границы и шаг окна или горизонта")
    if not all(type(v)==int and v>0 for v in (trials,policy_trials,threads)):
        raise ValueError("Проверьте число попыток и потоков")
    if not all(len(v) and min(v)>=0 and 0 in v for v in (stops,takes)):
        raise ValueError("Варианты стопа и цели должны включать 0 и не содержать отрицательных значений")
    seed_scales=list(dict.fromkeys(tuple(x) for x in seed_scales))
    if len(folds)<2: raise ValueError('Need at least two full validation blocks; collect more history')
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); core=data.load_core(root)
    # Study identity includes actual ordered raw input hashes and all research settings, not trial budget.
    data.clock.preflight(raw,[day for fold in folds for label in ('validation_a','validation_b') for day in fold[label]])
    hh=hashlib.sha256()
    for day in sorted(raw):
        hh.update(day.encode())
        for a in raw[day]: hh.update(np.ascontiguousarray(a).view(np.uint8))
    # Code hash avoids silent resume after execution/feature edits.
    for f in [Path(__file__),Path(data.__file__),Path(ex.__file__),Path(core.__file__),Path(data.clock.__file__)]: hh.update(f.read_bytes())
    cfg=dict(session_contract=data.clock.contract(),ticker=ticker,raw_hash=hh.hexdigest(),folds=folds,policy_trials=policy_trials,threads=threads,seed=seed,min_fills=min_fills,min_days=min_days,cost=cost,clf_params=clf_params or data.CLF_PARAMS,reg_params=reg_params or data.REG_PARAMS,window=window,horizon=horizon,stops=stops,takes=takes,initial_pairs=seed_scales,cluster=cluster,space=space)
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]; run=dest/key; run.mkdir(exist_ok=True); write_json(run/'training.json',cfg)
    st=optuna.create_study(study_name='robust_scale',storage=f'sqlite:///{(run/"study.sqlite3").as_posix()}',load_if_exists=True,direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=8))
    if not st.trials:
        for w,h in seed_scales:
            if w in range(window[0],window[1]+1,window[2]) and h in range(horizon[0],horizon[1]+1,horizon[2]): st.enqueue_trial(dict(window=w,horizon=h))
    # Train-only clusters are identical across W/H trials within each fold.
    cluster_objects=[data.fit_clusters(d,d.day.isin(f['train']),seed,threads,**(cluster or {})) for f in folds]
    def run_trial(t):
        w=t.suggest_int('window',*window[:2],step=window[2]); h=t.suggest_int('horizon',*horizon[:2],step=horizon[2])
        prior=next((x for x in st.trials if x.state in (optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED) and x.params==t.params and 'fold_rows' in x.user_attrs),None)
        if prior:
            for k,v in prior.user_attrs.items(): t.set_user_attr(k,v)
            t.set_user_attr('reused_trial',prior.number)
            if prior.state==optuna.trial.TrialState.PRUNED: raise optuna.TrialPruned('Duplicate ineligible scale')
            return prior.value
        z=data.scale_data(d,raw,w,h); rr=z.r.to_numpy(float); rows=[]; base=[]; protected=[]
        for fi,(fold,cl) in enumerate(zip(folds,cluster_objects)):
            tr=data.purged_mask(d,z,fold['train'],fold['validation_a'][0]); X,names=data.feature_matrix(d,z,cl)
            try: pair=data.fit_pair(X,rr,tr,threads,seed,clf_params,reg_params)
            except ValueError as e: raise optuna.TrialPruned(str(e))
            folder=run/'checkpoints'/f'w{w}_h{h}'/f'fold{fi}'; folder.mkdir(parents=True,exist_ok=True)
            pair[0].save_model(str(folder/'classifier.cbm')); pair[1].save_model(str(folder/'regressor.cbm'))
            F={}; P={}
            for period in ['validation_a','validation_b']:
                mask=d.day.isin(fold[period]).to_numpy(); pp,mu=data.predict_pair(pair,X[mask]); f=data.forecast(d.loc[mask],pp,mu,w,h,key); F[period]=f; P[period]=ex.prepare_with_signals(core,f)
            p,ra=ex.choose_policy(core,P['validation_a'],fold['validation_a'],cost,policy_trials,seed,min_fills,min_days,space=space)
            bp,bra=select_barriers(core,P['validation_a'],fold['validation_a'],p,cost,min_fills,min_days,stops,takes)
            for variant,pol,ar,collection in [('base',p,ra,base),('sl_tp',bp,bra,protected)]:
                br,_=ex.score_policy(core,P['validation_b'],pol,cost,fold['validation_b']); collection.append(br)
                rows.append(dict(fold=fi,variant=variant,train_start=fold['train'][0],train_end=fold['train'][-1],a_start=fold['validation_a'][0],a_end=fold['validation_a'][-1],b_start=fold['validation_b'][0],b_end=fold['validation_b'][-1],train_n=int(tr.sum()),policy=pol,a_return=ar['total_return'],a_objective=ar['objective'],b_return=br['total_return'],b_objective=br['objective'],b_fills=br['fills'],b_episodes=br['episodes'],b_traded_days=br['traded_days'],b_drawdown=br['drawdown']))
        values={v:robust_fold_score(r,min_fills,min_days) for v,r in [('base',base),('sl_tp',protected)]}
        # Store JSON-safe diagnostics (Optuna SQLite stores trial attrs).
        clean=json.loads(json.dumps(rows,default=lambda x:x.item() if isinstance(x,np.generic) else x,allow_nan=True)); t.set_user_attr('fold_rows',clean); t.set_user_attr('variant_scores',values)
        good=[(s,v) for v,s in values.items() if s is not None and np.isfinite(s)]
        if not good: raise optuna.TrialPruned('Insufficient activity on at least one B block')
        score,variant=max(good); t.set_user_attr('best_variant',variant); print(f'Trial {t.number}: W={w} H={h} robust {score:.4f} ({variant})',flush=True); return score
    def save(st,trial=None):
        rows=[]; fs=[]
        for t in st.trials:
            if t.state not in (optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED,optuna.trial.TrialState.FAIL): continue
            a=t.user_attrs; rows.append(dict(trial=t.number,window=t.params.get('window'),horizon=t.params.get('horizon'),state=t.state.name,objective=t.value if t.state==optuna.trial.TrialState.COMPLETE else np.nan,best_variant=a.get('best_variant'),base_score=a.get('variant_scores',{}).get('base'),sl_tp_score=a.get('variant_scores',{}).get('sl_tp'),reused_trial=a.get('reused_trial')))
            for r in a.get('fold_rows',[]): fs.append(dict(trial=t.number,**(r|dict(policy=json.dumps(r['policy'])))))
        pd.DataFrame(rows).to_csv(run/'trials.csv',index=False); pd.DataFrame(fs).to_csv(run/'folds.csv',index=False)
    done=sum(t.state in (optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED) for t in st.trials)
    if done<trials: st.optimize(run_trial,n_trials=trials-done,callbacks=[save])
    save(st); complete=[t for t in st.trials if t.state==optuna.trial.TrialState.COMPLETE and 'reused_trial' not in t.user_attrs]
    best=max(complete,key=lambda t:t.value) if complete else None
    write_json(run/'selection.json',dict(session_contract=data.clock.contract(),ticker=ticker,run_id=key,development_only=True,development_raw_hash=data.raw_fingerprint(raw),development_last_day=max(raw),selected=None if best is None or best.value<=0 else dict(trial=best.number,window=best.params['window'],horizon=best.params['horizon'],variant=best.user_attrs['best_variant'],objective=best.value),best_active=None if best is None else dict(trial=best.number,params=best.params,score=best.value),folds=folds,live_trading_approved=False))
    if best is not None:
        w,h=best.params['window'],best.params['horizon']; z=data.scale_data(d,raw,w,h); variant=best.user_attrs['best_variant']; selected_rows=[r for r in best.user_attrs['fold_rows'] if r['variant']==variant]
        cutoff_rows=[]
        for fi,(fold,cl,record) in enumerate(zip(folds,cluster_objects,selected_rows)):
            folder=run/'checkpoints'/f'w{w}_h{h}'/f'fold{fi}'; pair=(CatBoostClassifier(),CatBoostRegressor()); pair[0].load_model(str(folder/'classifier.cbm')); pair[1].load_model(str(folder/'regressor.cbm')); X,names=data.feature_matrix(d,z,cl); mask=d.day.isin(fold['validation_b']).to_numpy(); pp,mu=data.predict_pair(pair,X[mask]); f=data.forecast(d.loc[mask],pp,mu,w,h,key); pol=record['policy']; r=ledger_files(core,f,pol,fold['validation_b'],run,f'best_fold{fi}',cost)
            np.testing.assert_allclose(r['total_return'],record['b_return'],atol=1e-8,rtol=1e-7); assert r['fills']==record['b_fills'] and r['episodes']==record['b_episodes']
            cf,cd=ex.cutoff_forecasts(f,raw); cd.to_csv(run/f'best_fold{fi}_cutoff_diagnostics.csv',index=False)
            if not cf.empty:
                cr,_=ex.score_policy(core,ex.prepare_with_signals(core,cf),pol,cost,fold['validation_b']); cutoff_rows.append(dict(fold=fi,**cr))
        pd.DataFrame(cutoff_rows).to_csv(run/'exit_reconciliation.csv',index=False)
        if best.value>0:
            data.export_research_bundle(run/'candidate_bundle',ticker,dict(pair=pair,clusters=cl,feature_names=names,w=w,h=h),w,h,pol,variant,key,fold['train'][-1],dict(fold=fi,policy_selected_on=fold['validation_a'],scale_selected_on='all development B blocks',independent=False),cost)
    T=pd.read_csv(run/'trials.csv'); q=T[T.state.eq('COMPLETE') & T.reused_trial.isna()]; fig,axes=plt.subplots(1,2,figsize=(12,5)); axes[0].scatter(q.trial,q.objective,s=18); axes[0].plot(q.trial,q.objective.cummax(),color='orange'); axes[0].set(xlabel='Trial',ylabel='Robust Sortino'); axes[0].axhline(0,color='gray',lw=.8); sc=axes[1].scatter(q.window,q.horizon,c=q.objective,cmap='RdYlGn'); axes[1].set(xlabel='Window, trades',ylabel='Horizon, sec'); fig.colorbar(sc,ax=axes[1]); fig.tight_layout(); fig.savefig(run/'optimization.png',dpi=150); plt.close(fig)
    return run


def build_selection(root, ticker, end, *, split, search, seeds=()):
    """Одинаковый проход для 01 Mark 7 и первого запуска 01 Mark 8 с пустым каталогом."""
    from datetime import date
    date.fromisoformat(end)
    if not all(type(x)==int and x>0 for x in split.values()):
        raise ValueError("Размеры блоков должны быть положительными")
    d, raw, days = data.development(root, ticker, end)
    folds = data.folds_for(days, **split)
    if len(folds)<2:
        required = split['min_train'] + split['policy_days'] + 2 * split['validation_days']
        raise RuntimeError(f"{ticker} — {len(days)} дней после прогрева, нужно минимум {required} и два блока проверки")
    print(ticker, "• граница", end, "• фактический конец", max(raw), "• попыток всего", search["trials"])
    print(pd.DataFrame([{k: f"{v[0]} — {v[-1]} ({len(v)})" for k,v in f.items()} for f in folds]))
    parent = data.clock.scope(Path(root)/'research/tradeflow/mark_7/outputs')/ticker/'01_walkforward'
    run = walk_forward_search(root, ticker, d, raw, days, folds, parent, seed_scales=seeds, **search)
    info = json.loads((run/'selection.json').read_text(encoding='utf8'))
    if not info['best_active']:
        raise RuntimeError(f"{ticker} — ни один вариант не прошёл ограничения. См. {run/'trials.csv'}. Не подменяйте результат другим тикером.")
    from uuid import uuid4
    tmp=parent/(uuid4().hex+'.tmp')
    write_json(tmp,dict(ticker=ticker,run_id=run.name,session_contract=data.clock.contract()))
    tmp.replace(parent/'current.json')
    return run
