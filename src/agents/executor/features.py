"""Causal Trade Flow feature contract from order_flow_mark_6.4.ipynb cells 2–4."""
from collections import deque
import numpy as np
import pandas as pd

NS = 1_000_000_000
FEATURES = ['tfi','count','move','activity','impact','delta','persistence','concentration','vol']
ORDER = ['move','vol','tfi','count','activity','impact','delta','persistence','concentration']
COLS = ['share0','share1','share2','switch','tfi_25','abs_tfi','log_activity','impact_25','absorption_rate','persistence_25']
CLUSTER_COLS = [c+'_e60' for c in COLS]
REF = ['tfi','activity','move']

def normalize(raw):
    if raw is None or raw.empty:
        return pd.DataFrame(columns=['day','t','tradeno','price','quantity','s'])
    r=raw.copy(); r.columns=r.columns.str.lower()
    for dest,aliases in {'tradeno':['trade_id'],'price':['tradeprice'],'buysell':['side']}.items():
        if dest not in r:
            for k in aliases:
                if k in r: r[dest]=r[k]; break
    required={'ts','price','quantity','buysell','tradeno'}
    if not required<=set(r): raise ValueError(f'Missing {required-set(r)}')
    ts=pd.to_datetime(r.ts,errors='coerce')
    if ts.dt.tz is None: ts=ts.dt.tz_localize('Europe/Moscow',ambiguous='NaT',nonexistent='NaT')
    ts=ts.dt.tz_convert('UTC')
    r['t']=ts.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    r['day']=ts.dt.tz_convert('Europe/Moscow').dt.strftime('%Y-%m-%d')
    r['s']=r.buysell.astype(str).str.strip().str.upper().map({'B':1,'S':-1,'BUY':1,'SELL':-1,'1':1,'-1':-1,'1.0':1,'-1.0':-1})
    for k in ['price','quantity']: r[k]=pd.to_numeric(r[k],errors='coerce')
    r=r.dropna(subset=['day','s','price','quantity','tradeno']); r=r[np.isfinite(r.price)&np.isfinite(r.quantity)&r.price.gt(0)&r.quantity.gt(0)].copy()
    ids=pd.to_numeric(r.tradeno,errors='raise')
    if pd.api.types.is_float_dtype(ids) and (ids.abs()>=2**53).any(): raise ValueError('Unsafe float TRADENO')
    if not np.equal(ids,ids.astype('int64')).all(): raise ValueError('Nonintegral TRADENO')
    r['tradeno']=ids.astype('int64')
    return merge([r[['day','t','tradeno','price','quantity','s']]])

def merge(parts):
    z=pd.concat(parts,ignore_index=True).sort_values(['t','tradeno'],kind='stable')
    dup=z.duplicated(['day','tradeno'],keep=False)
    if dup.any():
        c=z.loc[dup].groupby(['day','tradeno'])[['t','price','quantity','s']].nunique()
        if c.gt(1).any().any(): raise ValueError('Conflicting trade IDs')
    return z.drop_duplicates(['day','tradeno']).reset_index(drop=True)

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

def arrays(z):
    return tuple(z[k].to_numpy(dtype=d) for k,d in [('t',np.int64),('price',float),('quantity',float),('s',np.int8)])

def decision_indices(t,step=5):
    if not len(t): return np.empty(0,dtype=int)
    buckets=t//(step*NS); dt=t[np.r_[True,buckets[1:]!=buckets[:-1]]]
    return np.searchsorted(t,dt,side='right')-1

def reference(z):
    t,p,q,s=arrays(z); ix=decision_indices(t)
    return window_features(t,p,q,s,25,ix)[REF].dropna().reset_index(drop=True)

def thresholds(history):
    r=pd.concat(history,ignore_index=True)
    return r.tfi.abs().median(),r.activity.median(),r.tfi.abs().quantile(.8),r.move.abs().quantile(.3)

class Window:
    """Vectorized chunks with bounded overlap. Persistence carries across chunks."""
    def __init__(self,w):
        self.w=w; self.tail=None; self.sign=np.nan; self.run=0
    def push(self,t,p,q,s):
        new=(t,p,q,s); n=len(t)
        if not n: return pd.DataFrame(columns=FEATURES,dtype='float32')
        a=new if self.tail is None else tuple(np.concatenate((old,v)) for old,v in zip(self.tail,new))
        prefix=len(a[0])-n; w=self.w
        f=window_features(*a,w,np.arange(prefix,len(a[0])))
        # Compute signs from float64 rolling totals (not rounded feature float32).
        den=pd.Series(a[2]).rolling(w,min_periods=w).sum()
        tf=(pd.Series(a[2]*a[3]).rolling(w,min_periods=w).sum()/den).to_numpy()[prefix:]
        signs=np.sign(tf); changes=np.r_[signs[0]!=self.sign, signs[1:]!=signs[:-1]]
        idx=np.arange(n); start=np.maximum.accumulate(np.where(changes,idx,-self.run))
        runs=idx-start+1; f['persistence']=np.where(np.isfinite(signs),runs,np.nan).astype('float32')
        self.sign=signs[-1]; self.run=int(runs[-1]) if np.isfinite(self.sign) else 0
        self.tail=tuple(x[-(2*w+1):].copy() for x in a)
        return f

class Regime:
    def __init__(self,ref):
        self.ref=ref; self.prev=None; self.last=None; self.num=np.zeros(len(COLS)); self.den=np.zeros(len(COLS))
    def update(self,t,b):
        if not np.isfinite([b[k] for k in REF]).all(): return None
        pc,ac,hi,lo=self.ref
        regime=2*int(abs(b.tfi)>=pc)+int(b.activity>=ac)
        v=np.asarray([regime==0,regime==1,regime==2,regime!=self.prev,b.tfi,abs(b.tfi),np.log1p(np.float32(b.activity)),b.impact,abs(b.tfi)>=hi and abs(b.move)<=lo,b.persistence],dtype=np.float32)
        decay=0. if self.last is None else np.exp2(-(t-self.last)/NS/60.)
        ok=np.isfinite(v); self.num*=decay; self.den*=decay; self.num[ok]+=v[ok]; self.den[ok]+=1
        self.prev=regime; self.last=t
        return np.divide(self.num,self.den,out=np.full(len(COLS),np.nan),where=self.den>0).astype('float32')
