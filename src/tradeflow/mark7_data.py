"""Causal data and model contract of current Mark 6.4 (formerly 6.6).
The raw/rolling functions below are extracted from that notebook unchanged.
Research code only; never sends orders or overwrites Mark 6.
"""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import log_loss
NS=1_000_000_000
NAT=np.iinfo(np.int64).min
FEATURES=['tfi','count','move','activity','impact','delta','persistence','concentration','vol']
ORDER=['move','vol','tfi','count','activity','impact','delta','persistence','concentration']
EWMA_COLS=['share0','share1','share2','share3','switch','tfi_25','abs_tfi','log_activity','impact_25','absorption_rate','persistence_25']
CLUSTER_COLS=[f'{c}_e60' for c in ['share0','share1','share2','switch','tfi_25','abs_tfi','log_activity','impact_25','absorption_rate','persistence_25']]
CLF_PARAMS=dict(iterations=174,depth=6,learning_rate=.04878345386663297,l2_leaf_reg=2.8327848221755256)
REG_PARAMS=dict(iterations=150,depth=5,learning_rate=.08)
PERIODS=['train','validation_a','validation_b','test']
STEP=5; MAX_ENTRY_WAIT=5.; MAX_EXIT_WAIT=5.; LABEL_BPS=8.

def find_root():
    return next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'research/tradeflow/mark_6/execution_core_mark_6_4.py').is_file() and (p/'src').is_dir())

def load_core(root):
    path=Path(root)/'research/tradeflow/mark_6'
    if str(path) not in sys.path: sys.path.insert(0,str(path))
    import execution_core_mark_6_4 as core
    if Path(core.__file__).resolve()!= (path/'execution_core_mark_6_4.py').resolve(): raise RuntimeError('Wrong execution core loaded')
    return core

def normalize(r,path):
    r=r.copy(); r.columns=r.columns.str.lower()
    required={'ts','price','quantity','buysell','tradeno'}
    if not required<=set(r): raise ValueError(f'{path}: missing {required-set(r)}')
    ts=pd.to_datetime(r.ts,errors='coerce')
    if ts.dt.tz is None: ts=ts.dt.tz_localize('Europe/Moscow',ambiguous='NaT',nonexistent='NaT')
    ts=ts.dt.tz_convert('UTC')
    r['t']=ts.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    r['day']=ts.dt.tz_convert('Europe/Moscow').dt.strftime('%Y-%m-%d')
    r['s']=r.buysell.astype(str).str.strip().str.upper().map({'B':1,'S':-1,'1':1,'-1':-1,'1.0':1,'-1.0':-1})
    for k in ['price','quantity']: r[k]=pd.to_numeric(r[k],errors='coerce')
    r=r.dropna(subset=['day','s','price','quantity','tradeno']); r=r[np.isfinite(r.price)&np.isfinite(r.quantity)&r.price.gt(0)&r.quantity.gt(0)].copy()
    # Keep numeric IDs numeric for same-timestamp trade order; no float conversion of integer IDs.
    r['tradeno']=pd.to_numeric(r.tradeno,errors='raise').astype('int64')
    return r[['day','t','tradeno','price','quantity','s']]

def merge_day(parts):
    z=pd.concat(parts,ignore_index=True).sort_values(['t','tradeno'],kind='stable')
    dup=z.duplicated('tradeno',keep=False)
    if dup.any():
        c=z.loc[dup].groupby('tradeno')[['t','price','quantity','s']].nunique()
        if c.gt(1).any().any(): raise ValueError('Conflicting records for the same trade ID: '+str(c[c.gt(1).any(axis=1)].head()))
    return z.drop_duplicates('tradeno').reset_index(drop=True),int(len(z)-z.tradeno.nunique())

def window_features(t,p,q,s,w,ix):
    p0=pd.Series(p); q0=pd.Series(q); s0=pd.Series(s,dtype='float64')
    denom=q0.rolling(w,min_periods=w).sum()
    tf=(q0*s0).rolling(w,min_periods=w).sum()/denom
    move=1e4*np.log(p0/p0.shift(w-1)); span=np.full(len(t),np.nan)
    if w<=len(t): span[w-1:]=(t[w-1:]-t[:len(t)-w+1])/NS
    act=np.divide(w-1,span,out=np.full(len(t),np.nan),where=span>0)
    direct=np.sign(tf.to_numpy()); change=np.r_[True,direct[1:]!=direct[:-1]] if len(t) else np.empty(0,dtype=bool)
    run=np.arange(len(t)); start=np.maximum.accumulate(np.where(change,run,0)) if len(t) else run
    persist=np.where(np.isfinite(direct),run-start+1,np.nan)
    values=dict(tfi=tf,count=s0.rolling(w,min_periods=w).mean(),move=move,activity=act,impact=direct*move.to_numpy(),delta=tf-tf.shift(w),persistence=persist,concentration=q0.rolling(w,min_periods=w).max()/denom,vol=1e4*np.log(p0).diff().rolling(w,min_periods=w).std())
    return pd.DataFrame({k:np.asarray(values[k],dtype=np.float64)[ix] for k in FEATURES}).replace([np.inf,-np.inf],np.nan).astype('float32')

def entry_data(t,p,dt):
    t=np.asarray(t,dtype=np.int64); p=np.asarray(p,dtype=np.float64); dt=np.asarray(dt,dtype=np.int64)
    if len(t)==0: return np.zeros(len(dt),dtype=np.int64),np.full(len(dt),np.nan),np.full(len(dt),NAT,dtype=np.int64)
    e=np.searchsorted(t,dt,side='right'); ok=e<len(t); safe=np.minimum(e,len(t)-1)
    ep=np.where(ok,p[safe],np.nan); et=np.where(ok,t[safe],NAT)
    return e,ep,et

def labels(t,p,dt,h):
    t=np.asarray(t,dtype=np.int64); p=np.asarray(p,dtype=np.float64); dt=np.asarray(dt,dtype=np.int64)
    if len(t)==0: return np.full(len(dt),np.nan),np.full(len(dt),NAT,dtype=np.int64)
    e,ep,et=entry_data(t,p,dt); safe_e=np.minimum(e,len(t)-1)
    # Horizon is measured from actual executable entry, not signal timestamp.
    valid_e=(e<len(t))&((t[safe_e]-dt)<=MAX_ENTRY_WAIT*NS)
    target=t[safe_e]+int(h)*NS; j=np.searchsorted(t,target,side='left'); safe_j=np.minimum(j,len(t)-1)
    good=valid_e&(j<len(t))&(j>e)&((t[safe_j]-target)<=MAX_EXIT_WAIT*NS)
    r=np.where(good,1e4*(p[safe_j]/p[safe_e]-1.),np.nan)
    return r,np.where(good,t[safe_j],NAT)

from src.tradeflow import session_clock as clock

def make_session(t,p,q,s, *, attach_exit=True):
    if len(t)<25: return pd.DataFrame()
    buckets=t//(STEP*NS); first=np.r_[True,buckets[1:]!=buckets[:-1]]; dt=t[first]
    ix=np.searchsorted(t,dt,side='right')-1
    z=window_features(t,p,q,s,25,ix).add_suffix('_25'); _,ep,et=entry_data(t,p,dt)
    z['ts']=pd.to_datetime(dt,unit='ns',utc=True); z['price']=p[ix]; z['entry_price']=ep; z['entry_ts']=pd.to_datetime(et,unit='ns',utc=True)
    z['session_end']=pd.to_datetime(int(t[-1]),unit='ns',utc=True); z['last_price']=p[-1]
    if attach_exit: clock.attach(z,t,p)
    return z

def build_base(raw,ticker, *, attach_exit=True):
    """Original four regimes and EWMA. Previous observed sessions only, max five."""
    frames=[]; history=[]
    for day in sorted(raw):
        t,p,q,s=raw[day]; z=make_session(t,p,q,s,attach_exit=attach_exit)
        if z.empty: continue
        ref=z[['tfi_25','activity_25','move_25']].dropna().copy()
        if ref.empty: continue
        if history:
            r=pd.concat(history,ignore_index=True); pc=r.tfi_25.abs().median(); ac=r.activity_25.median(); hi=r.tfi_25.abs().quantile(.8); lo=r.move_25.abs().quantile(.3)
            z=z.dropna(subset=['tfi_25','activity_25','move_25']).copy(); z['ticker']=ticker; z['day']=day
            z['regime']=2*(z.tfi_25.abs()>=pc).astype('int8')+(z.activity_25>=ac).astype('int8')
            z['absorption']=(z.tfi_25.abs()>=hi)&(z.move_25.abs()<=lo); z['initiative']=np.select([z.impact_25>lo,z.impact_25<-lo],[1,-1],default=0).astype('int8'); z['direction']=np.sign(z.tfi_25)
            z['episode']=z.absorption&~z.absorption.shift(fill_value=False)
            for k in range(4): z[f'share{k}']=(z.regime==k).astype('float32')
            z['switch']=z.regime.ne(z.regime.shift()).astype('float32'); z['abs_tfi']=z.tfi_25.abs(); z['log_activity']=np.log1p(z.activity_25); z['absorption_rate']=z.absorption.astype('float32')
            for c in EWMA_COLS: z[f'{c}_e60']=z[c].ewm(halflife=pd.Timedelta(seconds=60),times=z.ts,adjust=True).mean().astype('float32')
            z['smooth60']=z[[f'share{k}_e60' for k in range(4)]].to_numpy().argmax(axis=1).astype('int8')
            frames.append(z)
        history.append(ref); history=history[-5:]
    if not frames: raise RuntimeError('No usable sessions after warmup')
    d=pd.concat(frames,ignore_index=True).sort_values('ts').reset_index(drop=True)
    assert d.ts.is_unique and d.ts.is_monotonic_increasing
    return d

def load_raw(root,ticker,last_day=None):
    """Current data/realtime/<ticker>/<day>/trades.parquet; canonical actual MSK dates.
    Uses the existing live feature loader for normalization/dedup (no external service).
    """
    from src.agents.executor.features import normalize as normal, merge
    paths=sorted((Path(root)/'data/realtime'/ticker).glob('*/trades.parquet'))
    if not paths: raise FileNotFoundError(f'Нет ленты для {ticker}. Нужны data/realtime/{ticker}/<дата>/trades.parquet')
    parts={}
    for path in paths:
        # Folder dates can disagree with actual dates. Filter AFTER normalization.
        tape=pd.read_parquet(path)
        for col in tape.columns:
            if str(col).lower() in ("secid","ticker","symbol","instrument"):
                names=set(tape[col].dropna().astype(str).str.strip().str.upper().unique())
                if names and names!={ticker}:
                    raise ValueError(f"В папке {ticker} другая лента — {names} в {path}")
        z=normal(tape)
        if last_day is not None: z=z[z.day.le(last_day)]
        for day,g in z.groupby('day',sort=False): parts.setdefault(str(day),[]).append(g)
    raw={}
    for day,ps in sorted(parts.items()):
        z=merge(ps); raw[day]=tuple(z[c].to_numpy(dtype=d) for c,d in [('t',np.int64),('price',float),('quantity',float),('s',np.int8)])
    if not raw: raise RuntimeError('No allowed raw data')
    return raw

def load_old(root,ticker):
    """Use EXACT Mark 6.4 local checkpoint, not a reconstruction with changed splits."""
    from .research_setup import folder6
    out=folder6(root,ticker)
    m=json.loads((out/'manifest.json').read_text(encoding='utf-8')); ck=out/'checkpoints'/m['run_id']
    clock.require(m,out)
    cfg=json.loads((ck/'config.json').read_text(encoding='utf-8'))
    expected=hashlib.sha256((Path(root)/'research/tradeflow/mark_6/execution_core_mark_6_4.py').read_bytes()).hexdigest()
    if cfg.get('core')!=expected: raise RuntimeError('Historical execution core hash differs')
    for k,v in [('step',STEP),('label_bps',LABEL_BPS),('max_entry_wait',MAX_ENTRY_WAIT),('max_exit_wait',MAX_EXIT_WAIT)]:
        if cfg.get(k)!=v: raise RuntimeError(f'Unsupported historical contract {k}: {cfg.get(k)}')
    d=pd.read_parquet(ck/'base.parquet').reset_index(drop=True)
    if not d.ticker.eq(ticker).all() or not d.ts.is_unique: raise RuntimeError('Checkpoint mismatch')
    raw={}
    for path in sorted((ck/'raw').glob(f'{ticker}_*.npz')):
        with np.load(path,allow_pickle=False) as f: raw[path.stem[len(ticker)+1:]]=tuple(f[k] for k in ['t','p','q','s'])
    if not set(d.day)<=set(raw): raise RuntimeError('Missing canonical raw checkpoints')
    cov=pd.read_csv(out/'coverage.csv'); dates={}
    for r in cov.itertuples():
        dates[r.period]=[x for x in sorted(raw) if r.start<=x<=r.end]
        if len(dates[r.period])!=r.observed_days or sum(len(raw[x][0]) for x in dates[r.period])!=r.raw_trades or int(d.period.eq(r.period).sum())!=r.decision_events: raise RuntimeError('Coverage differs from published run')
    return out,ck,m,d,raw,dates,cfg

def fit_clusters(d,train,seed=13,threads=4,*,rows=3000,k=5,restarts=5,eps=1.5,min_samples=20):
    if not (rows>=k>=1 and restarts>=1 and eps>0 and min_samples>=1):
        raise ValueError("Проверьте параметры кластеризации")
    train=np.asarray(train,bool); assert len(train)==len(d) and train.sum()>=5
    X=d[CLUSTER_COLS].replace([np.inf,-np.inf],np.nan); med=X.loc[train].median().fillna(0); X=X.fillna(med)
    with threadpool_limits(limits=threads):
        sc=StandardScaler().fit(X.loc[train]); A=sc.transform(X.loc[train]).astype('float32'); rng=np.random.default_rng(seed); sample=A[rng.choice(len(A),min(rows,len(A)),replace=False)]
        km=KMeans(n_clusters=k,n_init=restarts,random_state=seed).fit(sample); db=DBSCAN(eps=eps,min_samples=min_samples).fit(sample)
        nn=NearestNeighbors(n_neighbors=1,n_jobs=threads).fit(db.components_) if len(db.core_sample_indices_) else None
    obj=dict(median=med,scaler=sc,kmeans=km,dbscan=db,dbscan_nearest_core=nn,cluster_cols=CLUSTER_COLS)
    k,b=cluster_predict(d.loc[train],obj)
    obj.update(k_values=sorted(set(k)),db_values=sorted(set(b)|{-1}))
    return obj

def cluster_predict(d,obj):
    X=d[CLUSTER_COLS].replace([np.inf,-np.inf],np.nan).fillna(obj['median']); A=obj['scaler'].transform(X).astype('float32')
    k=obj['kmeans'].predict(A); b=np.full(len(A),-1,dtype=int); nn=obj['dbscan_nearest_core']; db=obj['dbscan']
    if nn is not None:
        for i in range(0,len(A),50000):
            dist,ix=nn.kneighbors(A[i:i+50000]); b[i:i+50000]=np.where(dist[:,0]<=db.eps,db.labels_[db.core_sample_indices_[ix[:,0]]],-1)
    return k,b

def scale_data(d,raw,w,h):
    """One row per decision, label end in ns; features never use label values."""
    pieces=[]
    for day,g in d.groupby('day',sort=False):
        t,p,q,s=raw[day]; dt=g.ts.to_numpy(dtype='datetime64[ns]').astype(np.int64); ix=np.searchsorted(t,dt,side='right')-1
        assert (ix>=0).all()
        if w==25:
            z=g[[f'{c}_25' for c in FEATURES]].copy(); z.columns=FEATURES
        else:
            z=window_features(t,p,q,s,w,ix); z.index=g.index
        z['r'],z['end_ns']=labels(t,p,dt,h); pieces.append(z)
    return pd.concat(pieces).reindex(d.index)

def feature_matrix(d,z,clusters=None,flow=True,regime=True,extra=None):
    cols=ORDER if flow else ORDER[:2]; names=list(cols); parts=[z[cols].to_numpy(np.float32)]
    if regime:
        if clusters is None:
            k=d.kmeans.to_numpy(); b=d.dbscan.to_numpy(); raise ValueError('Pass explicit train-only cluster vocabulary')
        if 'stored_k' in clusters: k=d.kmeans.to_numpy(); b=d.dbscan.to_numpy()
        else: k,b=cluster_predict(d,clusters)
        kv,bv=clusters['k_values'],clusters['db_values']; parts.extend([d[CLUSTER_COLS].to_numpy(np.float32),np.column_stack([k==v for v in kv]+[b==v for v in bv])]); names+=CLUSTER_COLS+[f'kmeans_{v}' for v in kv]+[f'dbscan_{v}' for v in bv]
    if extra is not None:
        assert extra.index.equals(d.index); parts.append(extra.to_numpy(np.float32)); names+=list(extra.columns)
    return np.ascontiguousarray(np.concatenate(parts,axis=1),dtype=np.float32),names

def class_labels(r): return np.select([r<=-LABEL_BPS,r>=LABEL_BPS],[0,2],default=1).astype('int32')

def purged_mask(d,z,train_days,next_start):
    mask=d.day.isin(train_days).to_numpy() & np.isfinite(z.r.to_numpy())
    cutoff=pd.Timestamp(next_start,tz='Europe/Moscow').tz_convert('UTC').value
    mask &= (z.end_ns.to_numpy()!=NAT)&(z.end_ns.to_numpy()<cutoff)
    assert np.all(z.end_ns.to_numpy()[mask]<cutoff)
    return mask

def fit_pair(X,r,mask,threads=4,seed=13,clf_params=None,reg_params=None,min_n=100):
    y=class_labels(r); mask=np.asarray(mask,bool)&np.isfinite(r)
    if mask.sum()<min_n or len(np.unique(y[mask]))!=3: raise ValueError('Insufficient labels/classes')
    kw=dict(verbose=False,thread_count=threads,random_seed=seed,allow_writing_files=False)
    clf=CatBoostClassifier(**(clf_params or CLF_PARAMS),loss_function='MultiClass',**kw); reg=CatBoostRegressor(**(reg_params or REG_PARAMS),loss_function='RMSE',**kw)
    clf.fit(X[mask],y[mask]); reg.fit(X[mask],r[mask]); assert list(clf.classes_)==[0,1,2]
    return clf,reg

def predict_pair(pair,X):
    pp=pair[0].predict_proba(X); mu=pair[1].predict(X)
    assert np.isfinite(pp).all() and np.isfinite(mu).all() and np.allclose(pp.sum(1),1)
    return pp,mu

def forecast(d,pp,mu,w,h,run_id):
    f=d[['ticker','day','ts','price','entry_ts','entry_price','session_end','last_price',*clock.COLUMNS]].copy()
    f[['p_down','p_flat','p_up']]=pp; f['mu_bps']=mu; f['h']=h; f['window']=w; f['run_id']=run_id
    return f

def prediction_metrics(r,pp,mu,prior):
    ok=np.isfinite(r)
    if not ok.any(): return dict(n_labels=0,logloss=np.nan,prior_logloss=np.nan,mae=np.nan,zero_mae=np.nan)
    y=class_labels(r[ok]); p=np.broadcast_to(prior,(ok.sum(),3))
    return dict(n_labels=int(ok.sum()),logloss=log_loss(y,pp[ok],labels=[0,1,2]),prior_logloss=log_loss(y,p,labels=[0,1,2]),mae=float(np.mean(abs(mu[ok]-r[ok]))),zero_mae=float(np.mean(abs(r[ok]))))

def folds_for(days,min_train=15,policy_days=5,validation_days=5,max_folds=4):
    """Expanding training; A and B disjoint within each fold; B disjoint across folds.
    A may overlap earlier B (allowed expanding history). Never create tiny last fold.
    """
    days=sorted(set(days)); folds=[]
    for i in reversed(range(len(days)-validation_days,min_train+policy_days-1,-validation_days)):
        folds.append(dict(train=days[:i-policy_days],validation_a=days[i-policy_days:i],validation_b=days[i:i+validation_days]))
    return folds[-max_folds:]

def development(root,ticker,development_end):
    raw=load_raw(root,ticker,last_day=development_end); d=build_base(raw,ticker)
    days=[x for x in sorted(raw) if x>=d.day.min()]
    return d,raw,days


def raw_fingerprint(raw):
    h=hashlib.sha256()
    for day in sorted(raw):
        h.update(day.encode())
        for a in raw[day]:
            a=np.ascontiguousarray(a); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.view(np.uint8))
    return h.hexdigest()

def export_research_bundle(dest,ticker,obj,w,h,policy,variant,run_id,trained_through,selection_history,cost=6.):
    """Two files only. Selected fold model, no retraining. Schema 2 is research-only."""
    import pickle,platform,catboost,sklearn
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    payload=pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL); model_path=dest/f'{ticker}_model.pkl'
    meta=dict(schema_version=2,mark='7',ticker=ticker,variant=variant,run_id=run_id,window_trades=int(w),horizon_seconds=int(h),policy=policy['mode'],policy_params=policy['params'],signal_scale=float(policy['scale']),stop_bps=float(policy.get('stop_bps',0)),take_bps=float(policy.get('take_bps',0)),feature_order=obj['feature_names'],class_ids=[0,1,2],label_bps=LABEL_BPS,decision_step_seconds=STEP,max_entry_wait_seconds=MAX_ENTRY_WAIT,max_exit_wait_seconds=MAX_EXIT_WAIT,timezone='Europe/Moscow',research_roundtrip_bps=cost,required_live_cutoff='23:00',historical_cutoff=clock.setting(),session_contract=clock.contract(),trained_through=trained_through,selection_history=selection_history,model_file=model_path.name,model_sha256=hashlib.sha256(payload).hexdigest(),versions=dict(python=platform.python_version(),catboost=catboost.__version__,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),live_trading_approved=False,notes='Research only. Mark 6 executor supports schema 1 only. Implement streaming parity for new features/experts, real execution and cutoff before live use.')
    encoded=json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
    for path,b in [(model_path,payload),(dest/f'{ticker}_strategy.json',encoded)]:
        tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_bytes(b); tmp.replace(path)
    return dest
