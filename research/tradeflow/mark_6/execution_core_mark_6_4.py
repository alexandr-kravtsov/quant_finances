"""Mark 6.6: Mark 3.2 execution rules with explicit day-level accounting."""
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
    d=dict(eligible_dates=q.day.astype(str).unique().tolist(),raw_events=len(z),eligible_events=len(q),days_raw=z.day.nunique(),valid_rate=len(q)/max(1,len(z)),wait_median=float(wait[valid].median()),signal_q50=float(signal.abs().quantile(.5)),signal_q90=float(signal.abs().quantile(.9)),signal_q99=float(signal.abs().quantile(.99)),mu_q90=float(z.mu_bps.abs().quantile(.9)),mu_q99=float(z.mu_bps.abs().quantile(.99)),old_signal_ge_005=float((signal.abs()>=.05).mean()),old_signal_ge_025=float((signal.abs()>=.25).mean()),old_mu_ge_4=float((z.mu_bps.abs()>=4).mean()))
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
    daily=np.zeros(len(starts)-1,np.float64); day_fills=np.zeros(len(starts)-1,np.int64); day_episodes=np.zeros(len(starts)-1,np.int64)
    scores=active_average(ts,sig,starts,h,decay) if mode==4 else sig
    fee_rate=cost/20000.
    for k in range(len(starts)-1):
        a=starts[k]; b=starts[k+1]; prev=px[a]; qty=0.; intended=0.; opened_equity=0.; expiry=-1.; start=equity; fills0=fills; episodes0=episodes
        for i in range(a,b):
            p=px[i]; pnl=qty*(p-prev); equity+=pnl; gross+=pnl; prev=p
            if equity<=0 or not np.isfinite(equity):
                return np.array([np.nan,gross,fees,turnover/1e6,fills,episodes,np.nan,np.nan,dd,positive_days,traded_days,active_events,np.nan,0.]),daily,day_fills,day_episodes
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
        d=equity/start-1.; daily[k]=d; day_fills[k]=fills-fills0; day_episodes[k]=episodes-episodes0; pnl_day_sum+=d; pnl_day_sq+=d*d
        if d>0: positive_days+=1
        if fills>fills0: traded_days+=1
        if equity<=0: return np.array([np.nan,gross,fees,turnover/1e6,fills,episodes,np.nan,np.nan,dd,positive_days,traded_days,active_events,np.nan,0.]),daily,day_fills,day_episodes
    # accounting identity: final equity = 1m + gross - fees
    err=equity-(1e6+gross-fees)
    pf=win_sum/loss_sum if loss_sum>1e-12 else (np.inf if win_sum>0 else np.nan)
    return np.array([equity/1e6-1.,gross,fees,turnover/1e6,fills,episodes,exp_sum/episodes if episodes else np.nan,pf,dd,positive_days,traded_days,active_events,wins/episodes if episodes else np.nan,err]),daily,day_fills,day_episodes

MODENO={'timed':0,'reverse':1,'close_only':2,'latest':3,'active':4,'utility':5,'flat':6,'long_hold':7}
FIELDS=['total_return','gross','fees','turnover','fills','episodes','expectancy','pf','drawdown','positive_days','traded_days','active_events','win_rate','accounting_error']
def simulate(data,mode,scale=1.,threshold=.1,step=.5,band=0.,edge=0.,risk=1.,decay=1.,cost=6):
    arr,daily,day_fills,day_episodes=engine(*data,MODENO[mode],max(float(scale),1e-9),float(threshold),float(step),float(band),float(edge),float(risk),float(decay),float(cost))
    result=dict(zip(FIELDS,arr))
    if np.isfinite(result['total_return']):
        assert abs(result['accounting_error']) <= .01 + 1e-12*max(1e6,abs(result['gross']),abs(result['fees']),1e6*abs(1+result['total_return'])),result
        np.testing.assert_allclose(np.prod(1+daily)-1,result['total_return'],rtol=1e-9,atol=1e-10)
        assert day_fills.sum()==result['fills'] and day_episodes.sum()==result['episodes']
    for k in ['fills','episodes','positive_days','traded_days','active_events']: result[k]=int(result[k])
    return result,daily,day_fills,day_episodes

def daily_metrics(daily, dates, downside_floor=.001, annual_sessions=252):
    """All observed data days incl. no fills. MAR=0; floor is ONLY for objective."""
    r=np.asarray(daily,dtype=float); dates=pd.DatetimeIndex(pd.to_datetime(dates))
    assert len(r)==len(dates)>0 and dates.is_monotonic_increasing and dates.is_unique
    assert np.isfinite(r).all() and (r>-1).all()
    days=int((dates[-1]-dates[0]).days)+1
    log_growth=float(np.log1p(r).sum()); total=float(np.expm1(log_growth)); exp=log_growth*365.2425/days
    cagr=float(np.expm1(exp)) if exp<700 else np.nan
    downside=float(np.sqrt(np.mean(np.minimum(r,0.)**2))); mean=float(r.mean())
    sd=float(r.std(ddof=1)) if len(r)>1 else np.nan
    sortino=mean/downside*np.sqrt(annual_sessions) if downside>0 else np.nan
    sharpe=mean/sd*np.sqrt(annual_sessions) if sd>0 else np.nan
    return dict(total_return=total,annualized_return=cagr,calendar_days=days,observed_days=len(r),
                daily_mean=mean,downside_daily=downside,sortino=sortino,sharpe=sharpe,
                objective=mean/max(downside,downside_floor),negative_days=int((r<0).sum()),
                positive_days=int((r>0).sum()),zero_days=int((r==0).sum()),annualization_short=days<365)

def run_prepared(prepared,mode,params,scale,cost,dates,downside_floor=.001,annual_sessions=252,keep_daily=False):
    data,diag=prepared
    result,r,f,e=simulate(data,mode,scale=scale,cost=cost,**params)
    if not np.isfinite(result['total_return']): return result|dict(objective=np.nan),None
    day=pd.DataFrame({'day':diag['eligible_dates'],'return':r,'fills':f,'episodes':e}).set_index('day').reindex(dates,fill_value=0)
    assert len(day)==len(dates) and set(diag['eligible_dates'])<=set(dates)
    m=daily_metrics(day['return'],dates,downside_floor,annual_sessions)
    np.testing.assert_allclose(m['total_return'],result['total_return'],rtol=1e-9,atol=1e-10)
    assert day.fills.sum()==result['fills'] and day.episodes.sum()==result['episodes']
    result.update(m); result['equity_end']=1e6*(1+result['total_return'])
    result['traded_days']=int((day.fills>0).sum())
    if keep_daily:
        day['equity']=1e6*(1+day['return']).cumprod(); day=day.reset_index(names='day')
    return result,day if keep_daily else None

def self_test():
    def toy(prices,signals,mu=None,h=5.,last=None):
        p=np.asarray(prices,dtype=float); s=np.asarray(signals,dtype=float); ts=np.arange(len(p),dtype=float)*5
        return ts,ts+1,p,np.array([p[-1] if last is None else last]),s,np.asarray(mu if mu is not None else s*20,dtype=float),np.array([0,len(p)],dtype=np.int64),h
    r,d,f,e=simulate(toy([100,100,100],[1,1,1]),'reverse',cost=8)
    assert r['fills']==2 and r['episodes']==1 and abs(r['total_return']+.0008)<1e-10
    for p,s in [([100,110,110],[1,1,1]),([100,90,90],[-1,-1,-1])]:
        r,*_=simulate(toy(p,s),'reverse',cost=0); assert abs(r['total_return']-.1)<1e-10
    r,*_=simulate(toy([100,100,100],[1,-1,-1]),'reverse',cost=8); assert r['fills']==3 and r['episodes']==2 and abs(r['accounting_error'])<.01
    r,*_=simulate(toy([100,100],[0,0]),'flat'); assert r['fills']==0 and r['total_return']==0
    r,*_=simulate(toy([100,100,100],[1,1,1]),'timed',cost=0); assert r['fills']==4
    x=active_average(np.array([0.,2.,10.]),np.array([1.,1.,-1.]),np.array([0,3]),5.,1.); np.testing.assert_allclose(x,[1.,1.,-1.])
    dates=['2026-01-01','2026-01-03','2026-01-04']; r=np.array([.1,-.05,0.])
    m=daily_metrics(r,dates); np.testing.assert_allclose(m['total_return'],.045); np.testing.assert_allclose(m['annualized_return'],1.045**(365.2425/4)-1); np.testing.assert_allclose(m['downside_daily'],.05/np.sqrt(3)); assert m['calendar_days']==4 and m['observed_days']==3
    assert np.isnan(daily_metrics([0.,0.],dates[:2])['sortino']); assert daily_metrics([.01,0.],dates[:2])['objective']==5.
    t=pd.date_range('2026-01-01',periods=3,freq='5s',tz='UTC')
    z=pd.DataFrame(dict(day='2026-01-01',ts=t,entry_ts=[t[1]+pd.Timedelta(seconds=1),t[1]+pd.Timedelta(seconds=1),t[2]+pd.Timedelta(seconds=10)],session_end=t[-1]+pd.Timedelta(seconds=60),entry_price=100.,last_price=100.,p_up=[.3,.7,.5],p_down=[.7,.3,.5],mu_bps=1.,h=60))
    a,d=prepare(z,max_wait=10.); assert len(a[0])==2 and abs(a[4][0]-.4)<1e-10
    a,d=prepare(z,max_wait=5.); assert len(a[0])==1
    m,day=run_prepared((a,d),'reverse',{},1.,8.,['2026-01-01','2026-01-02'],keep_daily=True); assert len(day)==2 and day.iloc[1].fills==0 and day.iloc[1]['return']==0
    print('Execution / daily accounting / annualization tests OK')
