"""Synthetic regression tests. Run in repository root: python -m pytest tests/test_tradeflow_mark7.py -q.
No market data, no live orders. Actual Mark 6.4 core is imported unchanged.
"""
from pathlib import Path
import json, pickle
import numpy as np
import pandas as pd
import pytest
from src.tradeflow import mark7_data as d
from src.tradeflow import mark7_execution as e
from src.tradeflow import mark7_regimes as r
from src.tradeflow import mark7_experiments as x
from src.tradeflow import mark7_selection as s
ROOT=d.find_root()
CORE=d.load_core(ROOT)


def raw_fixture(n_days=12,n_ticks=420):
    rng=np.random.default_rng(42); raw={}
    for i,day in enumerate(pd.date_range('2026-01-01',periods=n_days,freq='D')):
        day=day.strftime('%Y-%m-%d'); t=pd.Timestamp(day+' 10:00',tz='Europe/Moscow').tz_convert('UTC').value+np.arange(n_ticks,dtype=np.int64)*d.NS
        t[51]=t[50]; signs=rng.choice([-1,1],n_ticks).astype(np.int8); p=100*np.exp(np.cumsum(rng.normal(0,.0008,n_ticks)+signs*.00015)); q=rng.integers(1,20,n_ticks).astype(float)
        t[-1]=d.clock.cutoff_ns(day)
        raw[day]=(t,p,q,signs)
    return raw


def toy(side=1,exit_price=101.,signal_price=101.):
    ts=pd.date_range('2026-01-01 10:00',periods=3,freq='5s',tz='Europe/Moscow').tz_convert('UTC')
    frame=pd.DataFrame(dict(day='2026-01-01',ts=ts,entry_ts=ts+pd.Timedelta(seconds=1),session_end=ts[-1]+pd.Timedelta(seconds=3),price=[100.,signal_price,exit_price],entry_price=[100.,exit_price,exit_price],last_price=exit_price,p_up=float(side>0),p_down=float(side<0),p_flat=0.,mu_bps=side*20.,h=15))
    return d.clock.attach(frame,[d.clock.cutoff_ns('2026-01-01')]*2,[exit_price]*2)

@pytest.mark.parametrize('side,end,expected',[(1,101,.01),(1,99,-.01),(-1,101,-.01),(-1,99,.01)])
def test_signed_pnl_and_ledger(side,end,expected):
    f=toy(side,end,end); p=e.prepare_with_signals(CORE,f); dates=['2026-01-01']; a,_=e.evaluate(CORE,p,'reverse',{},1.,0.,dates)
    b,ff,ee,xx=e.ledger(CORE,f,'reverse',{},1.,0.,5.,dates)
    assert np.isclose(a['total_return'],expected) and np.isclose(b['total_return'],expected); assert ff.qty_after.iloc[-1]==0 and len(ee)==1

@pytest.mark.parametrize('mode,params',[('timed',{}),('reverse',{}),('close_only',{}),('latest',dict(step=.25,band=.1)),('active',dict(step=.25,decay=.5)),('utility',dict(step=.25,edge=2.,risk=.1)),('flat',{})])
def test_risk_engine_disabled_exact_parity(mode,params):
    f=toy(-1,101,101); prep=e.prepare_with_signals(CORE,f); a,*_=CORE.simulate(prep[0],mode,scale=1.,cost=6.,**params); kw=e.DEFAULT|params
    b,*_=e.risk_engine(*prep[0],CORE.MODENO[mode],1.,*[kw[k] for k in e.DEFAULT],6.,prep[2].price.to_numpy(float),0.,0.)
    np.testing.assert_allclose(b,np.array([a[k] for k in CORE.FIELDS]),atol=1e-8,rtol=1e-8,equal_nan=True)

@pytest.mark.parametrize('side,price,stop,take,reason',[(1,99,40,0,'stop'),(-1,101,40,0,'stop'),(1,101,0,40,'take'),(-1,99,0,40,'take')])
def test_barrier_uses_known_signal_not_future_entry(side,price,stop,take,reason):
    f=toy(side,price,price); a,ff,ee,_=e.ledger(CORE,f,'reverse',{},1.,6.,5.,['2026-01-01'],stop,take)
    assert reason in set(ff.reason); q=ff[ff.reason.eq(reason)].iloc[0]; assert q.ts>q.signal_ts and q.qty_after==0
    f.loc[1,'price']=100.; b,ff2,_,_=e.ledger(CORE,f,'reverse',{},1.,6.,5.,['2026-01-01'],stop,take)
    assert not (ff2.reason.eq(reason)&ff2.signal_ts.eq(f.ts.iloc[1])).any()


def test_prefix_duplicate_warmup_and_purge():
    raw=raw_fixture(); full=d.build_base(raw,'SYN'); short=dict(raw); day=sorted(raw)[-1]; short[day]=tuple(a[:220] for a in raw[day]); pref=d.build_base(short,'SYN'); cols=['ts','regime','smooth60']+d.CLUSTER_COLS
    common=pref[pref.ts< pref.ts.max()]; actual=full[full.ts.isin(common.ts)]; pd.testing.assert_frame_equal(actual[cols].reset_index(drop=True),common[cols].reset_index(drop=True))
    assert full.day.min()>min(raw) and full.ts.is_unique
    sample=pd.DataFrame(dict(ts=['2026-01-01 10:00:00','2026-01-01 10:00:00'],price=[100.,100.],quantity=[1,1],buysell=['B','B'],tradeno=[42,42])); canon=d.normalize(sample,'test'); merged,n=d.merge_day([canon]); assert n==1 and len(merged)==1
    z=d.scale_data(full,raw,35,15); days=sorted(full.day.unique()); m=d.purged_mask(full,z,days[:4],days[4]); assert m.any(); assert (z.loc[m,'end_ns']<pd.Timestamp(days[4],tz='Europe/Moscow').tz_convert('UTC').value).all()
    t,p,_,_=raw[day]; idx,px,et=d.entry_data(t,p,np.array([t[50]])); assert idx[0]==52 and et[0]>t[50]


def test_hmm_online_unknown_and_serialization():
    raw=raw_fixture(); full=d.build_base(raw,'SYN'); train=sorted(full.day.unique())[:5]; model=r.fit_regime_model(full,train,ks=(3,),max_train_rows=600,threads=1,iters=3)
    p,hard,hs=r.regime_predictions(full,model); prefix=full.iloc[:200]; pp,_,hh=r.regime_predictions(prefix,model); np.testing.assert_allclose(pp,p[:200]); np.testing.assert_array_equal(hh,hs[:200]); assert set(model['fit_days'])<=set(train)
    xx=model['scaler'].transform(full[r.OBS_COLS].replace([np.inf,-np.inf],np.nan).fillna(model['median'])); seq=[]; prev=None; old=None
    for a,day in zip(xx,full.day):
        if old!=day: prev=None
        prev=r.filter_step(a,model['hmm'],prev); seq.append(prev); old=day
    np.testing.assert_allclose(seq,p,atol=1e-9); np.testing.assert_allclose(r.regime_predictions(full,pickle.loads(pickle.dumps(model)))[0],p)
    assert r.hysteresis(np.array([[.25]*4,[.8,.1,.05,.05],[.3,.3,.2,.2]]),['a']*3).tolist()==[-1,0,-1]
    table=r.regime_table(full,model); np.testing.assert_array_equal(table.ewma_60,full.smooth60)


def test_conditional_family_prediction_and_fit_boundaries():
    raw=raw_fixture(); full=d.build_base(raw,'SYN'); days=sorted(full.day.unique()); kw=dict(threads=1,ks=(3,),hmm_rows=500,hmm_iters=2,min_expert=60,min_class=5,clf_params=dict(iterations=5,depth=3),reg_params=dict(iterations=5,depth=3))
    model,z,mats,tr=x.fit_family(full,raw,35,15,days[:5],days[5],**kw); assert set(full.loc[tr,'day'])<=set(days[:5]); assert set(model['regime_model']['fit_days'])<=set(days[:5]); mask=full.day.isin(days[5:7]); a,_,_=x.family_predict(model,mats,mask); assert set(a)==set(x.VARIANTS)
    model2=pickle.loads(pickle.dumps(model)); zz,mm=x.family_matrices(full,raw,model2); b,_,_=x.family_predict(model2,mm,mask)
    for key in a: np.testing.assert_allclose(a[key][0],b[key][0]); np.testing.assert_allclose(a[key][1],b[key][1])
    part=full.iloc[:int(len(full)*.8)]; zz,mm=x.family_matrices(part,raw,model2); c,_,_=x.family_predict(model2,mm,part.day.isin(days[5:7]));
    for key in a: np.testing.assert_allclose(a[key][0],c[key][0]); np.testing.assert_allclose(a[key][1],c[key][1])


def test_cutoff_and_cost_grid():
    day='2026-01-01'; ts=pd.date_range(day+' 22:59:50',periods=5,freq='5s',tz='Europe/Moscow').tz_convert('UTC'); t=ts.to_numpy(dtype='datetime64[ns]').astype(np.int64); p=np.arange(100.,105.); f=pd.DataFrame(dict(day=day,ts=ts[:-1],entry_ts=ts[1:],entry_price=p[1:],price=p[:-1],session_end=ts[-1],last_price=p[-1],p_up=1.,p_down=0.,p_flat=0.,mu_bps=20.,h=15)); cf,diag=e.cutoff_forecasts(f,{day:(t,p,np.ones(5),np.ones(5))}); assert len(cf)==2 and diag.delay_sec.iloc[0]==0 and not diag.last_before_proxy.iloc[0]
    a,ff,ee,_=e.ledger(CORE,cf,'reverse',{},1.,6.,5.,[day]); assert ff.ts.iloc[-1].tz_convert('Europe/Moscow').hour==23
    grid=s.cost_summary(pd.DataFrame({'cost':[0,2,4,6],'total_return':[.01,-.01,.02,-.02]})); assert grid['nonmonotone'] and grid['highest_positive_grid_bps']==4 and grid['positive_from_zero_through_bps']==0


def test_walkforward_split():
    days=[str(x.date()) for x in pd.date_range('2026-01-01',periods=35)]; f=d.folds_for(days,15,5,5,3); assert len(f)==3; seen=set()
    for a in f:
        assert max(a['train'])<min(a['validation_a'])<=max(a['validation_a'])<min(a['validation_b']); assert not seen.intersection(a['validation_b']); seen.update(a['validation_b'])


def test_research_integrations(tmp_path,monkeypatch):
    """Run reduced old recovery/new search/regime discovery/conditional experiments.
    Test I/O adapter is used ONLY if parquet engine absent, never in notebook code.
    """
    import hashlib,importlib.util,optuna
    if importlib.util.find_spec('pyarrow') is None and importlib.util.find_spec('fastparquet') is None:
        monkeypatch.setattr(pd.DataFrame,'to_parquet',lambda self,path,**kwargs:self.to_pickle(path))
        monkeypatch.setattr(pd,'read_parquet',lambda path,**kwargs:pd.read_pickle(path))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Synthetic local repository, core borrowed unchanged from actual repository.
    import shutil
    root=tmp_path; mark=root/'research/tradeflow/mark_6'; mark.mkdir(parents=True)
    shutil.copy(Path(CORE.__file__),mark/'execution_core_mark_6_4.py')
    # The already imported core has identical bytes, but load_core guards path; use it in fixture.
    monkeypatch.setattr(d,'load_core',lambda _:CORE)
    raw=raw_fixture(); D=d.build_base(raw,'SYN'); days=sorted(D.day.unique()); splits={'train':days[:5],'validation_a':days[5:7],'validation_b':days[7:9],'test':days[9:]}
    D['period']=''; cov=[]
    for period,ds in splits.items():
        D.loc[D.day.isin(ds),'period']=period; cov.append(dict(period=period,start=ds[0],end=ds[-1],observed_days=len(ds),calendar_days=(pd.Timestamp(ds[-1])-pd.Timestamp(ds[0])).days+1,raw_trades=sum(len(raw[a][0]) for a in ds),decision_events=int(D.period.eq(period).sum())))
    cl=d.fit_clusters(D,D.period.eq('train'),threads=1); D['kmeans'],D['dbscan']=d.cluster_predict(D,cl)
    w,h=35,15; z=d.scale_data(D,raw,w,h); X,names=d.feature_matrix(D,z,cl); tr=d.purged_mask(D,z,splits['train'],splits['validation_a'][0]); params=dict(iterations=5,depth=3)
    pair=d.fit_pair(X,z.r.to_numpy(float),tr,threads=1,clf_params=params,reg_params=params); pp,mu=d.predict_pair(pair,X); f=d.forecast(D,pp,mu,w,h,'synthetic'); f['period']=D.period
    out=d.clock.out6(root,'SYN'); ck=out/'checkpoints/synthetic'; rpath=ck/'raw'; rpath.mkdir(parents=True); folder=ck/f'w{w}_h{h}'; folder.mkdir(); pair[0].save_model(str(folder/'classifier.cbm')); pair[1].save_model(str(folder/'regressor.cbm'))
    D.to_parquet(ck/'base.parquet'); f.to_parquet(out/'local_forecasts.parquet'); pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
    for day,a in raw.items(): np.savez(rpath/f'SYN_{day}.npz',**dict(zip(['t','p','q','s'],a)))
    config=dict(core=hashlib.sha256((mark/'execution_core_mark_6_4.py').read_bytes()).hexdigest(),step=5,label_bps=8.,max_entry_wait=5.,max_exit_wait=5.,cost=6.)
    s.write_json(ck/'config.json',config)
    pol=dict(mode='reverse',params={'threshold':.1},scale=.1,stop_bps=0.,take_bps=0.); metrics=[]
    for period,ds in splits.items():
        r0,_=e.score_policy(CORE,e.prepare_with_signals(CORE,f[f.period.eq(period)]),pol,6.,ds); metrics.append(dict(trial=0,period=period,cost=6.,max_entry_wait=5.,**r0))
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    s.write_json(out/'manifest.json',dict(session_contract=d.clock.contract(),run_id='synthetic',ticker='SYN',selected_trial=0,max_entry_wait=5.,policy_trials=12,scales=[dict(trial=0,window=w,h=h,mode='reverse',params=pol['params'],scale=.1)]))
    st=optuna.create_study(study_name='single_ticker_scale',storage=f'sqlite:///{(ck/"optuna.sqlite3").as_posix()}',direction='maximize')
    attrs=dict(mode='reverse',params=pol['params'],scale=.1,a={k:metrics[1][k] for k in ['total_return','fills','episodes']},b={k:metrics[2][k] for k in ['total_return','fills','episodes']})
    for _ in range(2): st.add_trial(optuna.trial.create_trial(params=dict(window=w,horizon=h),distributions=dict(window=optuna.distributions.IntDistribution(25,2000,step=5),horizon=optuna.distributions.IntDistribution(15,1200,step=5)),value=metrics[2]['objective'],user_attrs=attrs))
    m,S=s.recover_history(root,'SYN',tmp_path/'history',costs=e.COSTS,shortlist_n=1); assert len(S)==1 and len(m)==24
    assert json.loads((tmp_path/'history/historical_manifest.json').read_text())['complete_trials']==2
    meta=dict(session_contract=d.clock.contract(),mark='6.4',ticker='SYN',run_id='synthetic',class_ids=[0,1,2],window_trades=w,horizon_seconds=h,policy='reverse',policy_params=pol['params'],signal_scale=.1,max_entry_wait_seconds=5.,research_roundtrip_bps=6.)
    md=out/'export_compact/synthetic'; md.mkdir(parents=True); s.write_json(md/'SYN_strategy.json',meta)
    assert x.baseline_replay(root,'SYN',D,raw,tmp_path/'history').exact_metrics_match.all()
    # Старая проверка 6.4 длиннее периода разработки Mark 7. Последние дни
    # можно читать только для сверки. Ошибка в пересечении должна прерывать расчёт.
    limited={k:v for k,v in raw.items() if k<days[-1]}
    prefix=D[D.day.lt(days[-1])].copy()
    check=x.baseline_replay(root,'SYN',prefix,limited,tmp_path/'prefix')
    assert check.exact_metrics_match.all() and len(check)==4
    proof=json.loads((tmp_path/'prefix/baseline_status.json').read_text())
    assert proof["baseline_end"]==days[-1] and proof["development_last_day"]==days[-2]
    with pytest.raises(RuntimeError,match="eod_price"):
        x.baseline_replay(root,'SYN',prefix.assign(eod_price=0.),limited,tmp_path/'bad')
    with pytest.raises(RuntimeError,match="Календарь"):
        x.baseline_replay(root,'SYN',prefix,{k:v for k,v in limited.items() if k!=days[1]},tmp_path/'gap')
    assert not json.loads((tmp_path/'bad/baseline_status.json').read_text())['verified']
    assert len(D)>len(prefix)
    table,summary,model=x.discovery(root,'SYN',D,raw,days,tmp_path/'regimes',ks=(3,),threads=1,hmm_rows=500,hmm_iters=2); assert (tmp_path/'regimes/regimes.parquet').exists() and len(table)==len(D)
    folds=d.folds_for(days,4,2,2,2)
    M,C=x.conditional_experiment(root,'SYN',D,raw,folds,tmp_path/'conditional',threads=1,ks=(3,),hmm_rows=500,hmm_iters=2,min_expert=60,min_class=5,cost=0.,clf_params=params,reg_params=params,min_fills=2,min_days=1); assert len(M)==2*6*2 and set(C.variant)==set(x.VARIANTS)
    run=s.walk_forward_search(root,'SYN',D,raw,days,folds,tmp_path/'new',[(w,h)],trials=1,policy_trials=1,threads=1,min_fills=2,min_days=1,cost=0.,clf_params=params,reg_params=params); assert (run/'selection.json').exists() and (run/'trials.csv').exists()
