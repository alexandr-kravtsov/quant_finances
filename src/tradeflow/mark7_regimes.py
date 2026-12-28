"""Causal regimes. State ids are arbitrary; no imposed life cycle or ordering.
HMM estimates on Train using forward/backward EM, then ONLINE filter only.
"""
import numpy as np
import pandas as pd
from numba import njit
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .mark7_data import CLUSTER_COLS, NS

UNKNOWN=-1
OBS_COLS=['tfi_25','abs_tfi','log_activity','impact_25','persistence_25','absorption_rate','switch','move_25','vol_25']

def ewma_prob(d,half):
    out=pd.DataFrame(index=d.index,columns=range(4),dtype=float)
    for _,g in d.groupby('day',sort=False):
        for k in range(4): out.loc[g.index,k]=g[f'share{k}'].ewm(halflife=pd.Timedelta(seconds=half),times=g.ts,adjust=True).mean().to_numpy()
    return out.to_numpy(float)

def hysteresis(p,days,enter=.55,margin=.12,exit=.35):
    """No minimum duration and no retroactive state changes. UNKNOWN is explicit."""
    out=np.full(len(p),UNKNOWN,dtype=int); prev=UNKNOWN; last=None
    for i,(v,day) in enumerate(zip(p,days)):
        if day!=last: prev=UNKNOWN; last=day
        if not np.isfinite(v).all(): prev=UNKNOWN; continue
        j=int(np.argmax(v))
        if prev==UNKNOWN:
            if v[j]>=enter: prev=j
        elif j!=prev and v[j]>=enter and v[j]-v[prev]>=margin: prev=j
        elif v[prev]<exit: prev=UNKNOWN
        out[i]=prev
    return out

@njit(cache=False)
def fb(em,pi,trans,lengths,backward):
    n,k=em.shape; a=np.empty((n,k)); b=np.ones((n,k)); scales=np.empty(n); starts=0; xi=np.zeros((k,k)); initial=np.zeros(k)
    for count in lengths:
        end=starts+count
        for i in range(starts,end):
            v=pi.copy() if i==starts else a[i-1]@trans
            v=v*em[i]; s=max(v.sum(),1e-300); scales[i]=s; a[i]=v/s
        if backward:
            for i in range(end-2,starts-1,-1): b[i]=(trans@(em[i+1]*b[i+1]))/scales[i+1]
            for i in range(starts,end-1):
                tmp=a[i].reshape((k,1))*trans*(em[i+1]*b[i+1]).reshape((1,k)); xi+=tmp/max(tmp.sum(),1e-300)
        starts=end
    gamma=a*b
    for i in range(n): gamma[i]/=max(gamma[i].sum(),1e-300)
    starts=0
    for count in lengths: initial+=gamma[starts]; starts+=count
    return a,gamma,xi,initial,np.log(scales).sum()

def lengths_for(days):
    days=np.asarray(days); assert len(days)>0
    return np.diff(np.r_[0,np.flatnonzero(days[1:]!=days[:-1])+1,len(days)]).astype(np.int64)

def emission(X,means,var):
    logp=-.5*(np.log(2*np.pi*var).sum(axis=1)[None,:]+(((X[:,None,:]-means[None,:,:])**2)/var[None,:,:]).sum(axis=2))
    offset=logp.max(axis=1); return np.maximum(np.exp(logp-offset[:,None]),1e-300),offset

def fit_hmm(X,days,k=4,seed=13,iters=12,threads=4):
    X=np.ascontiguousarray(X,dtype=np.float64); lens=lengths_for(days); n,p=X.shape
    if n<max(k*20,100): raise ValueError('Insufficient Train for HMM')
    with threadpool_limits(limits=threads):
        km=KMeans(n_clusters=k,n_init=3,random_state=seed).fit(X)
    means=km.cluster_centers_.copy(); global_var=np.maximum(X.var(axis=0),1e-3)
    var=np.stack([np.maximum(X[km.labels_==j].var(axis=0),1e-3) if (km.labels_==j).sum()>1 else global_var for j in range(k)])
    pi=np.full(k,1/k); trans=np.ones((k,k)); trans+=np.eye(k)*4; trans/=trans.sum(1,keepdims=True)
    llhist=[]
    for _ in range(iters):
        em,off=emission(X,means,var); _,g,xi,ini,ll=fb(em,pi,trans,lens,True); llhist.append(float(ll+off.sum()))
        if not np.isfinite(g).all(): raise RuntimeError('Nonfinite HMM posterior')
        weights=np.maximum(g.sum(0),1e-12); means=(g.T@X)/weights[:,None]; var=np.maximum((g.T@(X*X))/weights[:,None]-means*means,1e-3)
        trans=xi+.1; trans/=trans.sum(1,keepdims=True); pi=ini+.1; pi/=pi.sum()
    em,off=emission(X,means,var); _,_,_,_,ll=fb(em,pi,trans,lens,False); ll=float(ll+off.sum()); params=(k-1)+k*(k-1)+2*k*p
    return dict(pi=pi,trans=trans,means=means,var=var,k=k,train_loglik=ll,bic=-2*ll+params*np.log(n),iterations=iters,loglik_history=llhist)

def filter_hmm(X,days,model):
    em,_=emission(np.asarray(X,float),model['means'],model['var']); a,*_=fb(em,model['pi'],model['trans'],lengths_for(days),False)
    assert np.isfinite(a).all() and np.allclose(a.sum(1),1)
    return a

def filter_step(x,model,previous=None):
    em,_=emission(np.asarray(x,float).reshape(1,-1),model['means'],model['var']); prior=model['pi'] if previous is None else np.asarray(previous)@model['trans']; v=prior*em[0]; return v/v.sum()

def fit_regime_model(d,train_days,ks=(3,4,5),max_train_rows=60000,seed=13,threads=4,iters=12,*,confidence=.50,enter=.55,margin=.12,exit=.35):
    if not (0<=exit<=enter<=1 and 0<=margin<=1 and 0<=confidence<=1 and iters>0 and len(ks)>0 and min(ks)>=2):
        raise ValueError("Проверьте пороги и параметры модели режимов")
    tr=d.day.isin(train_days); assert tr.any()
    X=d[OBS_COLS].replace([np.inf,-np.inf],np.nan); med=X.loc[tr].median().fillna(0); X=X.fillna(med); sc=StandardScaler().fit(X.loc[tr]); X=sc.transform(X)
    # Fit on latest COMPLETE Train sessions within a computational cap (never sample individual timestamps).
    dates=[]; count=0
    for day in reversed(sorted(set(d.loc[tr,'day']))):
        n=int(d.day.eq(day).sum())
        if dates and count+n>max_train_rows: break
        dates.append(day); count+=n
    fitmask=d.day.isin(dates).to_numpy(); assert np.all(tr.to_numpy()[fitmask])
    candidates=[fit_hmm(X[fitmask],d.day.to_numpy()[fitmask],k,seed,iters,threads) for k in ks]
    model=min(candidates,key=lambda x:x['bic']) # train-only heuristic; not an iid significance test
    return dict(confidence=confidence,switch=dict(enter=enter,margin=margin,exit=exit),median=med,scaler=sc,hmm=model,obs_cols=OBS_COLS,fit_days=sorted(dates),bic_table=[{k:m[k] for k in ['k','bic','train_loglik']} for m in candidates])

def regime_predictions(d,model):
    X=model['scaler'].transform(d[model['obs_cols']].replace([np.inf,-np.inf],np.nan).fillna(model['median']))
    p=filter_hmm(X,d.day,model['hmm']); hard=np.argmax(p,axis=1); hard[p.max(1)<model.get("confidence",.50)]=UNKNOWN
    hstate=hysteresis(p,d.day,**model.get("switch",{}))
    return p,hard,hstate

def extra_features(d,p,hstate):
    f=pd.DataFrame(p,index=d.index,columns=[f'hmm_p{k}' for k in range(p.shape[1])]); f['hmm_entropy']=-(p*np.log(np.maximum(p,1e-12))).sum(1)
    for k in range(-1,p.shape[1]): f[f'hmm_hysteresis_{k}']=(hstate==k).astype(float)
    # Causal age, starts on detection, not backdated.
    start=None; prev=None; day0=None; age=[]
    for ts,s,day in zip(d.ts,hstate,d.day):
        if s!=prev or day!=day0: start=ts
        age.append((ts-start).total_seconds()); prev=s; day0=day
    f['hmm_age_sec']=age
    return f

def regime_table(d,model,halves=(15,30,60,120,300)):
    out=d[['day','ts','price','tfi_25','activity_25','impact_25','persistence_25','absorption','regime']].copy().rename(columns={'regime':'raw'})
    for half in halves:
        p=ewma_prob(d,half); out[f'ewma_{half}']=np.argmax(p,axis=1)
        if half==60:
            for k in range(4): out[f'ewma_p{k}']=p[:,k]
            out['hysteresis_60']=hysteresis(p,d.day,**model.get("switch",{}))
    p,hard,hs=regime_predictions(d,model); out['hmm']=hard; out['hmm_hysteresis']=hs
    for k in range(p.shape[1]): out[f'hmm_p{k}']=p[:,k]
    return out

def describe_regimes(table,methods):
    episodes=[]; summary=[]; transitions=[]
    for name in methods:
        for day,g in table.groupby('day',sort=False):
            states=g[name].to_numpy(int); ts=g.ts; change=np.r_[True,states[1:]!=states[:-1]]; ids=np.flatnonzero(change); end=np.r_[ids[1:],len(g)-1]
            for j,(a,b) in enumerate(zip(ids,end)): episodes.append(dict(method=name,day=day,state=states[a],start=ts.iloc[a],end=ts.iloc[b],duration_sec=(ts.iloc[b]-ts.iloc[a]).total_seconds(),right_censored=j==len(ids)-1))
            hours=(ts.iloc[-1]-ts.iloc[0]).total_seconds()/3600
            summary.append(dict(method=name,day=day,events=len(g),switches=int(change.sum()-1),switches_per_hour=(change.sum()-1)/hours if hours>0 else np.nan,unknown_event_share=float((states==UNKNOWN).mean()),coverage_hours=hours))
            if len(states)>1:
                pairs,counts=np.unique(np.column_stack([states[:-1],states[1:]]),axis=0,return_counts=True)
                transitions.extend((name,day,int(a),int(b),int(n)) for (a,b),n in zip(pairs,counts))
    tr=pd.DataFrame(transitions,columns=['method','day','from','to','count']); tr['probability']=tr['count']/tr.groupby(['method','day','from'])['count'].transform('sum')
    return pd.DataFrame(episodes),pd.DataFrame(summary),tr
