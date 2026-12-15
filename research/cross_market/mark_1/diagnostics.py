"""Research labels may use future prices, but never feed execution. Fit only development."""
import numpy as np
import pandas as pd
from .core import NS,Quotes,targets_frame

def aligned(signals,stock,future,stock_mode,future_mode,horizon_s=140,quote_age_s=5):
    s=targets_frame(signals);a=Quotes(stock,stock_mode);b=Quotes(future,future_mode);rows=[]
    for r in s.itertuples():
        t=int(r.available_ns);end=t+round(horizon_s*NS)
        if end>=int(r.close_ns):continue
        vals=[x.at(r.session,tt,quote_age_s) for x,tt in [(a,t),(b,t),(a,end),(b,end)]]
        if any(v is None for v in vals):continue
        p,f,p2,f2=[(float(v.bid)+float(v.ask))/2 for v in vals]
        rows.append(dict(session=r.session,available_ns=t,label_end_ns=end,mu_bps=getattr(r,'mu_bps',np.nan),confidence=getattr(r,'confidence',np.nan),stock=p,future=f,stock_spread_bps=1e4*(float(vals[0].ask)-float(vals[0].bid))/p,future_spread_bps=1e4*(float(vals[1].ask)-float(vals[1].bid))/f,stock_quote_age_s=(t-int(vals[0].event_ns))/NS,future_quote_age_s=(t-int(vals[1].event_ns))/NS,stock_bid_size=float(vals[0].bid_size),stock_ask_size=float(vals[0].ask_size),future_bid_size=float(vals[1].bid_size),future_ask_size=float(vals[1].ask_size),basis_bps=1e4*np.log(f/p),stock_return_bps=1e4*np.log(p2/p),future_return_bps=1e4*np.log(f2/f),divergence_bps=1e4*np.log(f2/f)-1e4*np.log(p2/p)))
    return pd.DataFrame(rows)

def transfer_diagnostics(z,test_start):
    z=z.sort_values('available_ns').copy();z['period']=np.where(z.session.astype(str)<test_start,'development','test')
    dev=z[z.period=='development'];test=z[z.period=='test'];x=dev.mu_bps.to_numpy(float);y=dev.future_return_bps.to_numpy(float);ok=np.isfinite(x)&np.isfinite(y)
    if len(dev)<3 or len(test)<1 or ok.sum()<3 or np.dot(x[ok],x[ok])<=0:raise ValueError('Insufficient development/test for coefficient')
    beta=float(np.dot(x[ok],y[ok])/np.dot(x[ok],x[ok]));z['transfer_mu_bps']=z.mu_bps*beta
    # Rolling beta uses only labels that have matured at the next observation.
    matured=[];pending=[];betas=[]
    import heapq
    for i,r in enumerate(z.itertuples()):
        while pending and pending[0][0]<=r.available_ns:matured.append(heapq.heappop(pending)[2:])
        v=np.asarray(matured[-100:],float)
        betas.append(float(np.cov(v[:,0],v[:,1],ddof=0)[0,1]/np.var(v[:,0])) if len(v)>=10 and np.var(v[:,0])>0 else np.nan)
        heapq.heappush(pending,(r.label_end_ns,i,r.stock_return_bps,r.future_return_bps))
    z['trailing_beta']=betas
    edges=np.unique(np.quantile(dev.confidence.dropna(),[0,.25,.5,.75,1]));edges=np.r_[-np.inf,edges[1:-1],np.inf];z['confidence_bucket']=pd.cut(z.confidence,edges,include_lowest=True,duplicates='drop').astype(str)
    z['direction_hit']=(np.sign(z.mu_bps)==np.sign(z.future_return_bps)).astype(float);z['transfer_abs_error']=(z.transfer_mu_bps-z.future_return_bps).abs();z['raw_abs_error']=(z.mu_bps-z.future_return_bps).abs()
    buckets=z.groupby(['period','confidence_bucket'],observed=True).agg(n=('mu_bps','size'),hit=('direction_hit','mean'),mae=('transfer_abs_error','mean'),raw_mae=('raw_abs_error','mean'),future_mean=('future_return_bps','mean')).reset_index()
    # Lead-lag over nonuniform decision samples: event-step offsets, not seconds.
    lag=[]
    for period,g in z.groupby('period'):
        for k in range(-5,6):
            v=[]
            for _,day in g.groupby('session'):
                v.append(pd.DataFrame({'a':day.stock_return_bps,'b':day.future_return_bps.shift(-k)}))
            x=pd.concat(v).dropna();lag.append(dict(period=period,decision_step_offset=k,n=len(x),correlation=x.a.corr(x.b) if len(x)>1 else np.nan))
    return z,buckets,pd.DataFrame(lag),dict(coefficient=beta,fit_period='development',test_start=test_start,development_rows=len(dev),test_rows=len(test),method='OLS through origin, labels evaluated after horizon, frozen test coefficient; not used by baseline execution')
