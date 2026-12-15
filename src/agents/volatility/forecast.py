"""Volatility and movement forecasts. H seconds from executable entry, exact Mark 6.4 labels.
All return/volatility units: bps, bps². No directional in-sample forecasts in fit features.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from scipy.stats import spearmanr
from .data import NS,NAT,ns,raw_day,PERIODS,COST

EPS=1e-8

def intervals(grid,lp,prefix,start,end,v0,v1):
    """Squared increments: explicit endpoints + strictly interior clock grid."""
    l=np.searchsorted(grid,start,side='right'); r=np.searchsorted(grid,end,side='left')-1
    out=(v1-v0)**2; ok=(l<=r)&(l<len(grid))&(r>=0)
    if np.any(ok):
        a,b=l[ok],r[ok]; out[ok]=(lp[a]-v0[ok])**2+(prefix[b]-prefix[a])+(v1[ok]-lp[b])**2
    return out

def build_day(g,t,p,h,window,step,wait,exit_wait):
    g=g.copy().reset_index(drop=True); dt=ns(g.ts); logp=1e4*np.log(p)
    pref=np.r_[0.,np.cumsum(np.diff(logp)**2)]; ix=np.searchsorted(t,dt,'right')-1
    assert (ix>=0).all(); np.testing.assert_allclose(p[ix],g.price,rtol=1e-7,atol=1e-7)
    assert np.all(ns(g.session_end)==t[-1]); np.testing.assert_allclose(g.last_price,p[-1],rtol=1e-7)
    e=np.searchsorted(t,dt,'right'); es=np.minimum(e,len(t)-1); has=e<len(t)
    expected_et=np.where(has,t[es],NAT); np.testing.assert_array_equal(ns(g.entry_ts),expected_et)
    np.testing.assert_allclose(g.entry_price,np.where(has,p[es],np.nan),rtol=1e-7,atol=1e-7,equal_nan=True)
    target=t[es]+int(h*NS); j=np.searchsorted(t,target,'left'); js=np.minimum(j,len(t)-1)
    good=has&((t[es]-dt)<=wait*NS)&(j<len(t))&(j>e)&((t[js]-target)<=exit_wait*NS)
    stepns=int(step*NS); grid=np.arange((t[0]+stepns-1)//stepns*stepns,t[-1]+1,stepns,dtype=np.int64)
    gi=np.searchsorted(t,grid,'right')-1; gl=logp[gi]; gp=np.r_[0.,np.cumsum(np.diff(gl)**2)] if len(grid) else np.empty(0)
    for mult in (1,5,20):
        start=dt-int(h*mult*NS); si=np.searchsorted(t,start,'right')-1; safe=np.maximum(si,0); ok=si>=0
        event=(pref[ix]-pref[safe])/mult
        clock=intervals(grid,gl,gp,start,dt,logp[safe],logp[ix])/mult
        g[f'past_event_rv_{mult}']=np.where(ok,event,np.nan); g[f'past_clock_rv_{mult}']=np.where(ok,clock,np.nan)
        if mult==1: g['past_count']=np.where(ok,ix-safe,np.nan)
    wi=np.maximum(ix-window,0); g['past_wtrade_rv']=np.where(ix>=window,pref[ix]-pref[wi],np.nan)
    g['past_wtrade_move']=np.where(ix>=window,logp[ix]-logp[wi],np.nan)
    tick_ewm=pd.Series(np.r_[np.nan,np.diff(logp)**2]).ewm(span=max(2,window),adjust=False,min_periods=5).mean().to_numpy()
    g['ewma_event_rv']=tick_ewm[ix]*g.past_count.to_numpy()
    if len(grid):
        ce=pd.Series(np.r_[np.nan,np.diff(gl)**2]).ewm(span=max(2,h/step),adjust=False,min_periods=3).mean().to_numpy()
        ci=np.searchsorted(grid,dt,'right')-1; g['ewma_clock_rv']=np.where(ci>=0,ce[np.maximum(ci,0)]*h/step,np.nan)
    else: g['ewma_clock_rv']=np.nan
    g['future_event_rv']=np.where(good,pref[js]-pref[es],np.nan)
    g['future_clock_rv']=np.where(good,intervals(grid,gl,gp,t[es],t[js],logp[es],logp[js]),np.nan)
    g['future_ret_bps']=np.where(good,1e4*(p[js]/p[es]-1),np.nan)
    g['future_abs_bps']=g.future_ret_bps.abs(); g['future_trade_count']=np.where(good,j-e,np.nan)
    g['target_end']=pd.to_datetime(np.where(good,t[js],NAT),unit='ns',utc=True)
    g['target_start']=pd.to_datetime(np.where(good,t[es],NAT),unit='ns',utc=True)
    sec=g.ts.dt.tz_convert('Europe/Moscow').dt.hour*3600+g.ts.dt.minute*60+g.ts.dt.second
    g['clock_sin']=np.sin(2*np.pi*sec/86400); g['clock_cos']=np.cos(2*np.pi*sec/86400)
    for c in ('regime','kmeans','dbscan'):
        # Do not impose ordinal ordering on regime IDs. Include fixed common IDs only.
        if c in g:
            for k in (-1,0,1,2,3,4): g[f'{c}_{k}']=g[c].eq(k).astype(float)
    return g

def build_dataset(b):
    cfg=b['cfg']; meta=b['meta']; pieces=[]
    for day,g in b['forecasts'].groupby('day',sort=True):
        t,p,_,_=raw_day(b,day)
        pieces.append(build_day(g,t,p,cfg['h'],cfg['window'],meta['decision_step_seconds'],b['wait'],meta['max_exit_wait_seconds']))
    z=pd.concat(pieces,ignore_index=True).sort_values('ts').reset_index(drop=True)
    assert z.ts.is_unique and (z.loc[z.target_end.notna(),'target_end']>z.loc[z.target_end.notna(),'ts']).all()
    return z

def feature_columns(z):
    return [c for c in z if c.startswith(('past_','ewma_','clock_','regime_','kmeans_','dbscan_'))]

def purged(z,period,next_period):
    # Full-day splits already prevent overnight targets; explicit end check nevertheless.
    boundary=z.loc[z.period.eq(next_period),'ts'].min()
    return z.period.eq(period)&z.target_end.notna()&(z.target_end<boundary)

def probability_targets(ret,cost=COST):
    # Fees on both entry and terminal exit notional, exactly in bps of entry notional.
    fee=cost/2*(2+ret/1e4)
    long=ret>fee; short=-ret>fee
    return {'prob_move':ret.abs()>cost,'prob_long':long,'prob_short':short}

def fit_forecasts(z,threads=4):
    from catboost import CatBoostRegressor,CatBoostClassifier
    z=z.copy(); cols=feature_columns(z); X=z[cols].replace([np.inf,-np.inf],np.nan)
    tr=purged(z,'train','validation_a'); assert tr.sum()>=100
    kw=dict(iterations=200,depth=5,learning_rate=.05,random_seed=63,verbose=False,thread_count=threads,allow_writing_files=False)
    models={}
    for name in ('clock','event'):
        y=np.log(z[f'future_{name}_rv'].clip(lower=EPS)); ok=tr&y.notna()
        cb=CatBoostRegressor(**kw); cb.fit(X.loc[ok],y[ok]); z[f'cb_{name}_rv']=np.exp(np.clip(cb.predict(X),-18,25)); models[f'cb_{name}_rv']=cb
        # HAR-style regression on log past variance at H,5H,20H, train-only imputation.
        A=np.log(z[[f'past_{name}_rv_{k}' for k in (1,5,20)]].clip(lower=EPS))
        goodcols=A.columns[A.loc[ok].notna().any()]; A=A[goodcols]
        if len(goodcols):
            imp=SimpleImputer(strategy='median'); lr=LinearRegression(); lr.fit(imp.fit_transform(A.loc[ok]),y[ok]); z[f'har_{name}_rv']=np.exp(np.clip(lr.predict(imp.transform(A)),-18,25)); models[f'har_{name}_rv']=(imp,lr,list(goodcols))
    cb=CatBoostRegressor(**kw); cb.fit(X.loc[tr],np.log1p(z.loc[tr,'future_abs_bps'])); z['pred_abs']=np.maximum(0,np.expm1(cb.predict(X))); models['abs']=cb
    for name,y in probability_targets(z.future_ret_bps).items():
        yy=y[tr].astype(int)
        if yy.nunique()<2: z[name]=float(yy.mean()); models[name]=float(yy.mean())
        else:
            cb=CatBoostClassifier(**kw,loss_function='Logloss'); cb.fit(X.loc[tr],yy); z[name]=cb.predict_proba(X)[:,1]; models[name]=cb
    for q in (.1,.5,.9):
        cb=CatBoostRegressor(**kw,loss_function=f'Quantile:alpha={q}'); cb.fit(X.loc[tr],z.loc[tr,'future_ret_bps']); z[f'ret_q{int(q*100)}']=cb.predict(X); models[f'q{q}']=cb
    # Quantile crossing is explicitly recorded, not silently repaired.
    z['quantile_crossing']=(z.ret_q10>z.ret_q50)|(z.ret_q50>z.ret_q90)
    z['pred_rv']=z.cb_clock_rv
    return z,models,cols,int(tr.sum())

def evaluate(z):
    rows=[]; perday=[]
    for period in PERIODS:
        g=z[z.period.eq(period)&z.target_end.notna()]
        for name in ('clock','event'):
            candidates=[f'past_{name}_rv_1',f'ewma_{name}_rv',f'cb_{name}_rv',f'har_{name}_rv']; candidates=[c for c in candidates if c in g]
            # Equal observations for all competitors, explicit coverage.
            k=g.dropna(subset=[f'future_{name}_rv']+candidates).copy()
            for pred in candidates:
                a=k[f'future_{name}_rv'].clip(lower=EPS); p=k[pred].clip(lower=EPS); loss=a/p-np.log(a/p)-1
                rows.append(dict(period=period,target=name,model=pred,n=len(k),coverage=len(k)/max(1,len(g)),qlike=loss.mean(),mae_log=np.abs(np.log(a)-np.log(p)).mean(),rmse_log=np.sqrt(np.mean((np.log(a)-np.log(p))**2)),spearman=spearmanr(a,p).statistic if len(k)>2 else np.nan))
                for day,gg in k.assign(qlike=loss).groupby('day'): perday.append(dict(period=period,target=name,model=pred,day=day,qlike=gg.qlike.mean(),n=len(gg)))
        if len(g):
            rows.append(dict(period=period,target='absolute_return',model='CatBoost',n=len(g),mae=np.abs(g.future_abs_bps-g.pred_abs).mean(),spearman=spearmanr(g.future_abs_bps,g.pred_abs).statistic))
            for name,y in probability_targets(g.future_ret_bps).items():
                p=g[name].clip(1e-8,1-1e-8); rows.append(dict(period=period,target=name,model='CatBoost',n=len(g),auc=roc_auc_score(y,p) if y.nunique()==2 else np.nan,brier=brier_score_loss(y,p),logloss=log_loss(y,p,labels=[0,1])))
            for q in (.1,.5,.9):
                err=g.future_ret_bps-g[f'ret_q{int(q*100)}']; rows.append(dict(period=period,target=f'return_quantile_{q}',model='CatBoost',n=len(g),pinball=np.maximum(q*err,(q-1)*err).mean(),empirical_coverage=(err<=0).mean(),crossing_rate=g.quantile_crossing.mean()))
    return pd.DataFrame(rows),pd.DataFrame(perday)
