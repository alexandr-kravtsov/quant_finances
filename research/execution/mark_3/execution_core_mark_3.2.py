"""Shared Execution Mark 3.2 engine; identical during scale selection and final evaluation."""
import numpy as np
import pandas as pd
from numba import njit
MAX_ENTRY_WAIT=5.
MIN_FILLS_REPORT=10
# Подготовка массива событий: фильтры только по факту исполнения, не по будущей доходности.
# При нескольких сигналах до одной следующей сделки берём последний известный сигнал.
def prepare(z,max_wait=MAX_ENTRY_WAIT):
    z=z.sort_values(['day','ts']).copy()
    signal=z.p_up-z.p_down
    wait=(z.entry_ts-z.ts).dt.total_seconds()
    valid=(wait>0)&(wait<=max_wait)&z.entry_ts.lt(z.session_end)&np.isfinite(z.entry_price)&z.entry_price.gt(0)&np.isfinite(z.last_price)&z.last_price.gt(0)
    q=z.loc[valid].sort_values(['day','entry_ts','ts']).drop_duplicates(['day','entry_ts'],keep='last').reset_index(drop=True)
    if len(q):
        ts_ns=q.ts.to_numpy(dtype='datetime64[ns]').astype('int64'); et_ns=q.entry_ts.to_numpy(dtype='datetime64[ns]').astype('int64')
        origin=ts_ns[0]; ts=(ts_ns-origin)/1e9; et=(et_ns-origin)/1e9
        assert np.all(et>ts)
        starts=np.r_[0,np.flatnonzero(q.day.to_numpy()[1:]!=q.day.to_numpy()[:-1])+1,len(q)].astype(np.int64)
        assert all(np.all(np.diff(et[a:b])>0) for a,b in zip(starts[:-1],starts[1:])), 'Нарушена хронология исполнения'
        px=q.entry_price.to_numpy(dtype=np.float64)
        last=q.last_price.to_numpy(dtype=np.float64)[starts[1:]-1]
        sig=(q.p_up-q.p_down).to_numpy(dtype=np.float64)
        mu=q.mu_bps.to_numpy(dtype=np.float64)
    else:
        ts=et=px=last=sig=mu=np.empty(0,dtype=np.float64); starts=np.array([0],dtype=np.int64)
    h=float(z.h.iloc[0]); assert z.h.eq(h).all() and h>0
    d=dict(raw_events=len(z),eligible_events=len(q),days_raw=z.day.nunique(),valid_rate=len(q)/max(1,len(z)),wait_median=float(wait[valid].median()),signal_q50=float(signal.abs().quantile(.5)),signal_q90=float(signal.abs().quantile(.9)),signal_q99=float(signal.abs().quantile(.99)),mu_q90=float(z.mu_bps.abs().quantile(.9)),mu_q99=float(z.mu_bps.abs().quantile(.99)),old_signal_ge_005=float((signal.abs()>=.05).mean()),old_signal_ge_025=float((signal.abs()>=.25).mean()),old_mu_ge_4=float((z.mu_bps.abs()>=4).mean()))
    return (ts,et,px,last,sig,mu,starts,h),d

@njit(cache=False)
def active_average(ts,signal,starts,h,decay):
    # Экспоненциально взвешенные сигналы с конечным сроком жизни h.
    a=np.empty(len(signal),np.float64)
    tau=max(1.,h*decay)
    for k in range(len(starts)-1):
        l=starts[k]; numerator=0.; denominator=0.
        for i in range(starts[k],starts[k+1]):
            if i>starts[k]:
                f=np.exp(-(ts[i]-ts[i-1])/tau); numerator*=f; denominator*=f
            while l<i and ts[i]-ts[l]>=h:
                f=np.exp(-(ts[i]-ts[l])/tau); numerator-=f*signal[l]; denominator-=f; l+=1
            numerator+=signal[i]; denominator+=1.
            a[i]=numerator/max(denominator,1e-12)
    return a

@njit(cache=False)
def engine(ts,et,px,last,sig,mu,starts,h,mode,scale,threshold,step,band,edge,risk,decay,cost):
    # mode: 0 timed, 1 reverse, 2 close_only, 3 latest, 4 active, 5 utility, 6 flat, 7 long_hold
    equity=1e6; peak=equity; dd=0.; gross=0.; fees=0.; turnover=0.; fills=0; episodes=0; wins=0; win_sum=0.; loss_sum=0.; exp_sum=0.; positive_days=0; active_events=0; traded_days=0; pnl_day_sum=0.; pnl_day_sq=0.
    scores=active_average(ts,sig,starts,h,decay) if mode==4 else sig
    fee_rate=cost/20000.
    for k in range(len(starts)-1):
        a=starts[k]; b=starts[k+1]; prev=px[a]; qty=0.; intended=0.; opened_equity=0.; expiry=-1.; start=equity; fills0=fills
        for i in range(a,b):
            p=px[i]; pnl=qty*(p-prev); equity+=pnl; gross+=pnl; prev=p
            if equity<=0 or not np.isfinite(equity):
                return np.array([np.nan,gross,fees,turnover/1e6,fills,episodes,np.nan,np.nan,dd,positive_days,traded_days,active_events,np.nan,0.])
            w=qty*p/equity; s=scores[i]/scale; side=1. if s>0 else -1. if s<0 else 0.
            target=intended
            if mode==0:
                if qty!=0 and et[i]>=expiry: target=0.
                elif qty==0 and abs(s)>=threshold: target=side; expiry=et[i]+h
            elif mode==1:
                if abs(s)>=threshold: target=side
            elif mode==2:
                if abs(s)>=threshold:
                    if qty==0: target=side
                    elif qty*side<0: target=0.
            elif mode==3 or mode==4:
                desired=0. if abs(s)<threshold else min(1.,max(-1.,s))
                target=min(1.,max(-1.,np.round(desired/step)*step))
                if abs(target-intended)<band: target=intended
            elif mode==5:
                # utility in bps: current quantity = zero turnover alternative.
                # Cost for changing position now; edge is extra safety margin.
                best=w*mu[i]-risk*w*w; target=intended
                for j in range(int(round(2/step))+1):
                    cand=-1.+j*step
                    if abs(cand-w)<band: continue
                    value=cand*mu[i]-(cost/2.+edge)*abs(cand-w)-risk*cand*cand
                    if value>best+1e-12:
                        best=value; target=cand
            elif mode==6: target=0.
            else: target=1.
            if abs(target-intended)>1e-12:
                new=target*equity/p; delta=new-qty; notional=abs(delta*p)
                if notional>1e-7:
                    old=qty; before=equity; fee=notional*fee_rate; equity-=fee; fees+=fee; turnover+=notional; fills+=1
                    # При развороте разделяем закрывающую и открывающую части комиссии.
                    if old!=0. and (new==0. or old*new<0.):
                        close_fee=abs(old*p)*fee_rate
                        net=before-close_fee-opened_equity; episodes+=1; exp_sum+=net
                        if net>0: wins+=1; win_sum+=net
                        else: loss_sum-=net
                        opened_equity=0.
                        if new!=0.: opened_equity=before-close_fee
                    elif old==0. and new!=0.: opened_equity=before
                    qty=new; intended=target
            if qty!=0.: active_events+=1
            peak=max(peak,equity); dd=min(dd,equity/peak-1.)
        if qty!=0.:
            pnl=qty*(last[k]-prev); equity+=pnl; gross+=pnl
            notional=abs(qty*last[k]); fee=notional*fee_rate; equity-=fee; fees+=fee; turnover+=notional; fills+=1
            net=equity-opened_equity; episodes+=1; exp_sum+=net
            if net>0: wins+=1; win_sum+=net
            else: loss_sum-=net
        peak=max(peak,equity); dd=min(dd,equity/peak-1.)
        d=equity/start-1.; pnl_day_sum+=d; pnl_day_sq+=d*d
        if d>0: positive_days+=1
        if fills>fills0: traded_days+=1
        if equity<=0: return np.array([np.nan,gross,fees,turnover/1e6,fills,episodes,np.nan,np.nan,dd,positive_days,traded_days,active_events,np.nan,0.])
    # accounting identity: final equity = 1m + gross - fees
    err=equity-(1e6+gross-fees)
    pf=win_sum/loss_sum if loss_sum>1e-12 else (np.inf if win_sum>0 else np.nan)
    return np.array([equity/1e6-1.,gross,fees,turnover/1e6,fills,episodes,exp_sum/episodes if episodes else np.nan,pf,dd,positive_days,traded_days,active_events,wins/episodes if episodes else np.nan,err])

MODENO={'timed':0,'reverse':1,'close_only':2,'latest':3,'active':4,'utility':5,'flat':6,'long_hold':7}
FIELDS=['total_return','gross','fees','turnover','fills','episodes','expectancy','pf','drawdown','positive_days','traded_days','active_events','win_rate','accounting_error']
def simulate(data,mode,scale=1.,threshold=.1,step=.5,band=0.,edge=0.,risk=1.,decay=1.,cost=8):
    result=dict(zip(FIELDS,engine(*data,MODENO[mode],max(float(scale),1e-9),float(threshold),float(step),float(band),float(edge),float(risk),float(decay),float(cost))))
    if np.isfinite(result['total_return']): assert abs(result['accounting_error'])<.01,result
    for k in ['fills','episodes','positive_days','traded_days','active_events']: result[k]=int(result[k])
    result['days']=len(data[-2])-1
    result['status']='no_eligible_events' if len(data[0])==0 else 'invalid_equity' if not np.isfinite(result['total_return']) else 'flat' if result['fills']==0 else 'sparse' if result['fills']<MIN_FILLS_REPORT else 'active'
    return result

# Fixed small policy library, including the profitable historical anchors. No Test tuning.
# Utility uses mu in bps; reverse/close_only use q90-normalized directional probability.
POLICIES=[('reverse',dict(threshold=x)) for x in [.75,1.25,1.9461425419468603,2.5]]
POLICIES += [('close_only',dict(threshold=x)) for x in [1.25,1.9461425419468603]]
POLICIES += [('utility',dict(step=.1,band=0.,edge=x,risk=.1)) for x in [0.,2.,6.,8.]]
POLICIES += [('utility',dict(step=.5,band=.25,edge=8.382279813752039,risk=.15765987377478807))]
POLICIES += [('timed',dict(threshold=1.25))]

def choose_policy(data, cost=6., min_fills=10, min_days=2):
    a,diag=prepare(data)
    scale=max(float(diag['signal_q90']),1e-9)
    rows=[]
    for mode,p in POLICIES:
        r=simulate(a,mode,scale=scale,cost=cost,**p)
        rows.append((mode,p,r))
    eligible=[x for x in rows if np.isfinite(x[2]['total_return']) and x[2]['fills']>=min_fills and x[2]['traded_days']>=min_days]
    best=max(eligible,key=lambda x:x[2]['total_return']) if eligible else None
    if best is None or best[2]['total_return']<=0:
        mode,p='flat',{}; r=simulate(a,mode,scale=scale,cost=cost)
    else: mode,p,r=best
    return mode,p,scale,r,diag,rows

def evaluate(data,mode,p,scale,cost=6.):
    a,diag=prepare(data); return simulate(a,mode,scale=scale,cost=cost,**p),diag

def self_test():
    # Обязательные unit tests: комиссия, отсутствие фиктивного оборота, PnL, шорт, разворот,
    # нейтральная позиция, отсутствие событий, срок жизни сигнала, повторные timestamps.
    def toy(prices,signals,mu=None,h=5.,last=None):
        p=np.asarray(prices,dtype=float); s=np.asarray(signals,dtype=float); ts=np.arange(len(p),dtype=float)*5
        return ts,ts+1,p,np.array([p[-1] if last is None else last]),s,np.asarray(mu if mu is not None else s*20,dtype=float),np.array([0,len(p)],dtype=np.int64),h
    r=simulate(toy([100,100,100],[1,1,1]),'reverse',cost=8)
    assert r['fills']==2 and abs(r['total_return']+.0008)<1e-10,r
    r=simulate(toy([100,110,110],[1,1,1]),'reverse',cost=0)
    assert r['fills']==2 and abs(r['total_return']-.1)<1e-10,r
    r=simulate(toy([100,90,90],[-1,-1,-1]),'reverse',cost=0)
    assert r['fills']==2 and abs(r['total_return']-.1)<1e-10,r
    r=simulate(toy([100,100,100],[1,-1,-1]),'reverse',cost=8)
    assert r['fills']==3 and abs(r['accounting_error'])<.01 and r['total_return']<-.0015,r
    r=simulate(toy([100,100,100],[.01,.01,.01]),'reverse',threshold=.1)
    assert r['fills']==0 and r['total_return']==0 and r['status']=='flat',r
    r=simulate(toy([100,100,100],[.01,.01,.01]),'reverse',scale=.01,threshold=.1)
    assert r['fills']==2,r
    r=simulate(toy([100,100,100],[1,1,1],h=5),'timed',cost=0)
    assert r['fills']==4,r
    r=simulate(toy([100,100],[0,0],mu=[0,0]),'utility',cost=8)
    assert r['fills']==0,r
    x=active_average(np.array([0.,2.,10.]),np.array([1.,1.,-1.]),np.array([0,3]),5.,1.)
    assert np.allclose(x,[1.,1.,-1.]),x
    empty=(np.empty(0),)*6+(np.array([0],dtype=np.int64),5.)
    assert simulate(empty,'flat')['status']=='no_eligible_events'
    t=pd.date_range('2026-01-01',periods=3,freq='5s',tz='UTC')
    z=pd.DataFrame(dict(day='2026-01-01',ts=t,entry_ts=[t[1]+pd.Timedelta(seconds=1),t[1]+pd.Timedelta(seconds=1),t[2]+pd.Timedelta(seconds=10)],session_end=t[-1]+pd.Timedelta(seconds=60),entry_price=100.,last_price=100.,p_up=[.3,.7,.5],p_down=[.7,.3,.5],mu_bps=1.,h=60))
    a,d=prepare(z,max_wait=10.); assert len(a[0])==2 and abs(a[4][0]-.4)<1e-10,(a,d)
    a,d=prepare(z,max_wait=5.); assert len(a[0])==1 and d['eligible_events']==1,(a,d)
    print('Execution unit tests OK')
