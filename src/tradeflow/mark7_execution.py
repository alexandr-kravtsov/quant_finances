"""Mark 6.4 execution adapter. Baseline uses original unmodified engine.
Optional research SL/TP: barrier observed at decision timestamp, then next trade.
No intrabar stop guarantee, no live trading. All prices are tape proxies.
"""
from src.tradeflow import session_clock as clock
import numpy as np
import pandas as pd
from numba import njit
import optuna
from .mark7_data import load_core, NS

MODES=['timed','reverse','close_only','latest','active','utility']
DEFAULT=dict(threshold=.1,step=.5,band=0.,edge=0.,risk=1.,decay=1.)
COSTS=(0.,2.,4.,6.,8.,12.)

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
def risk_engine(ts,et,px,last,sig,mu,starts,h,mode,scale,threshold,step,band,edge,risk,decay,cost,signal_px,stop_bps,take_bps):
    # mode: 0 timed, 1 reverse, 2 close_only, 3 latest, 4 active, 5 utility, 6 flat, 7 long_hold
    equity=1e6; peak=equity; dd=0.; gross=0.; fees=0.; turnover=0.; fills=0; episodes=0; wins=0; win_sum=0.; loss_sum=0.; exp_sum=0.; positive_days=0; active_events=0; traded_days=0; pnl_day_sum=0.; pnl_day_sq=0.
    daily=np.zeros(len(starts)-1,np.float64); day_fills=np.zeros(len(starts)-1,np.int64); day_episodes=np.zeros(len(starts)-1,np.int64)
    scores=active_average(ts,sig,starts,h,decay) if mode==4 else sig
    fee_rate=cost/20000.
    for k in range(len(starts)-1):
        a=starts[k]; b=starts[k+1]; prev=px[a]; qty=0.; intended=0.; opened_equity=0.; expiry=-1.; ep_ref=0.; start=equity; fills0=fills; episodes0=episodes
        for i in range(a,b):
            p=px[i]; pnl=qty*(p-prev); equity+=pnl; gross+=pnl; prev=p
            if equity<=0 or not np.isfinite(equity):
                return np.array([np.nan,gross,fees,turnover/1e6,fills,episodes,np.nan,np.nan,dd,positive_days,traded_days,active_events,np.nan,0.]),daily,day_fills,day_episodes
            w=qty*p/equity; s=scores[i]/scale; side=1. if s>0 else -1. if s<0 else 0.
            target=intended
            # Only a price already observed at signal time can trigger an exit.
            signed_move=(1. if qty>0 else -1.)*10000.*(signal_px[i]/ep_ref-1.) if qty!=0. and ep_ref>0. else 0.
            stop_hit=qty!=0. and stop_bps>0. and signed_move<=-stop_bps
            take_hit=qty!=0. and take_bps>0. and signed_move>=take_bps
            if stop_hit or take_hit:
                target=0.; expiry=-1.
            elif mode==0:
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
                    if new!=0. and (old==0. or old*new<0.): ep_ref=p
                    elif new==0.: ep_ref=0.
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

def replay_engine(ts,et,px,last,sig,mu,starts,h,mode,scale,threshold,step,band,edge,risk,decay,cost, event_times, signal_times, close_times, dates, signal_px, stop_bps, take_bps):
    # mode: 0 timed, 1 reverse, 2 close_only, 3 latest, 4 active, 5 utility, 6 flat, 7 long_hold
    fills_log=[]; episodes_log=[]; exposure_log=[]
    equity=1e6; peak=equity; dd=0.; gross=0.; fees=0.; turnover=0.; fills=0; episodes=0; wins=0; win_sum=0.; loss_sum=0.; exp_sum=0.; positive_days=0; active_events=0; traded_days=0; pnl_day_sum=0.; pnl_day_sq=0.
    daily=np.zeros(len(starts)-1,np.float64); day_fills=np.zeros(len(starts)-1,np.int64); day_episodes=np.zeros(len(starts)-1,np.int64)
    scores=active_average(ts,sig,starts,h,decay) if mode==4 else sig
    fee_rate=cost/20000.
    for k in range(len(starts)-1):
        ep_start=None; ep_side=0; ep_initial=0.; ep_max=0.
        a=starts[k]; b=starts[k+1]; prev=px[a]; qty=0.; intended=0.; opened_equity=0.; expiry=-1.; ep_ref=0.; start=equity; fills0=fills; episodes0=episodes
        for i in range(a,b):
            p=px[i]; pnl=qty*(p-prev); equity+=pnl; gross+=pnl; prev=p
            if equity<=0 or not np.isfinite(equity):
                raise RuntimeError("Invalid equity during replay")
            w=qty*p/equity; s=scores[i]/scale; side=1. if s>0 else -1. if s<0 else 0.
            target=intended
            # Only a price already observed at signal time can trigger an exit.
            signed_move=(1. if qty>0 else -1.)*10000.*(signal_px[i]/ep_ref-1.) if qty!=0. and ep_ref>0. else 0.
            stop_hit=qty!=0. and stop_bps>0. and signed_move<=-stop_bps
            take_hit=qty!=0. and take_bps>0. and signed_move>=take_bps
            if stop_hit or take_hit:
                target=0.; expiry=-1.
            elif mode==0:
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
                    fills_log.append(dict(day=dates[k],ts=event_times[i],signal_ts=signal_times[i],price=p,qty_before=old,qty_after=new,delta=delta,fee=fee,equity=equity,target=target,reason='stop' if stop_hit else 'take' if take_hit else 'signal'))
                    # При развороте разделяем закрывающую и открывающую части комиссии.
                    if old!=0. and (new==0. or old*new<0.):
                        close_fee=abs(old*p)*fee_rate
                        net=before-close_fee-opened_equity; episodes+=1; exp_sum+=net
                        if net>0: wins+=1; win_sum+=net
                        else: loss_sum-=net
                        episodes_log.append(dict(day=dates[k],entry_ts=ep_start,exit_ts=event_times[i],side=ep_side,net=net,initial_equity=ep_initial,max_abs_exposure=ep_max,reason='reverse' if new!=0 else 'stop' if stop_hit else 'take' if take_hit else 'signal'))
                        opened_equity=0.
                        if new!=0.: opened_equity=before-close_fee
                    elif old==0. and new!=0.: opened_equity=before
                    if new!=0 and (old==0 or old*new<0):
                        ep_start=event_times[i]; ep_side=int(np.sign(new)); ep_initial=opened_equity; ep_max=0.
                    if new!=0. and (old==0. or old*new<0.): ep_ref=p
                    elif new==0.: ep_ref=0.
                    qty=new; intended=target
            actual=qty*p/equity
            if qty!=0.: active_events+=1; ep_max=max(ep_max,abs(actual))
            exposure_log.append(dict(day=dates[k],ts=event_times[i],exposure=actual,target=intended,equity=equity))
            peak=max(peak,equity); dd=min(dd,equity/peak-1.)
        if qty!=0.:
            pnl=qty*(last[k]-prev); equity+=pnl; gross+=pnl
            notional=abs(qty*last[k]); fee=notional*fee_rate; equity-=fee; fees+=fee; turnover+=notional; fills+=1
            fills_log.append(dict(day=dates[k],ts=close_times[k],signal_ts=pd.NaT,price=last[k],qty_before=qty,qty_after=0.,delta=-qty,fee=fee,equity=equity,target=0.,reason='day_end'))
            net=equity-opened_equity; episodes+=1; exp_sum+=net
            episodes_log.append(dict(day=dates[k],entry_ts=ep_start,exit_ts=close_times[k],side=ep_side,net=net,initial_equity=ep_initial,max_abs_exposure=ep_max,reason='day_end'))
            if net>0: wins+=1; win_sum+=net
            else: loss_sum-=net
        exposure_log.append(dict(day=dates[k],ts=close_times[k],exposure=0.,target=0.,equity=equity))
        peak=max(peak,equity); dd=min(dd,equity/peak-1.)
        d=equity/start-1.; daily[k]=d; day_fills[k]=fills-fills0; day_episodes[k]=episodes-episodes0; pnl_day_sum+=d; pnl_day_sq+=d*d
        if d>0: positive_days+=1
        if fills>fills0: traded_days+=1
        if equity<=0: raise RuntimeError("Invalid equity during replay")
    return fills_log,episodes_log,exposure_log

def prepare_with_signals(core,f,wait=5.):
    arr,diag=core.prepare(f,max_wait=wait)
    q=clock.executable(f,wait)
    assert len(q)==len(arr[0]); assert np.isfinite(q.price).all() and q.price.gt(0).all()
    for a,b in zip(arr[6][:-1],arr[6][1:]):
        if b-a>1: assert (q.ts.iloc[a+1:b].to_numpy()>=q.entry_ts.iloc[a:b-1].to_numpy()).all()
    return arr,diag,q

def evaluate(core,prep,mode,params,scale,cost,dates,stop_bps=0.,take_bps=0.,keep_daily=False,downside_floor=.001):
    arr,diag,q=prep
    if not stop_bps and not take_bps:
        return core.run_prepared((arr,diag),mode,params,scale,cost,dates,downside_floor,252,keep_daily)
    p=DEFAULT|params
    x,daily,ff,ee=risk_engine(*arr,core.MODENO[mode],max(float(scale),1e-9),*[float(p[k]) for k in DEFAULT],float(cost),q.price.to_numpy(float),float(stop_bps),float(take_bps))
    r=dict(zip(core.FIELDS,x))
    for k in ['fills','episodes','positive_days','traded_days','active_events']: r[k]=int(r[k])
    if not np.isfinite(r['total_return']): return r|dict(objective=np.nan),None
    assert abs(r['accounting_error'])<.01 and ff.sum()==r['fills'] and ee.sum()==r['episodes']
    d=pd.DataFrame(dict(day=diag['eligible_dates'],**{'return':daily},fills=ff,episodes=ee)).set_index('day').reindex(dates,fill_value=0)
    m=core.daily_metrics(d['return'],dates,downside_floor,252); np.testing.assert_allclose(m['total_return'],r['total_return'],atol=1e-9,rtol=1e-8)
    r.update(m); r['equity_end']=1e6*(1+r['total_return'])
    if keep_daily: d['equity']=1e6*(1+d['return']).cumprod(); return r,d.reset_index(names='day')
    return r,None

def ledger(core,f,mode,params,scale,cost,wait,dates,stop_bps=0.,take_bps=0.):
    prep=prepare_with_signals(core,f,wait); arr,diag,q=prep
    ends=q.iloc[arr[6][1:]-1].session_end.tolist(); kw=DEFAULT|params
    ff,ee,xx=replay_engine(*arr,core.MODENO[mode],max(float(scale),1e-9),**kw,cost=cost,event_times=q.entry_ts.tolist(),signal_times=q.ts.tolist(),close_times=ends,dates=diag['eligible_dates'],signal_px=q.price.to_numpy(float),stop_bps=stop_bps,take_bps=take_bps)
    ff,ee,xx=map(pd.DataFrame,(ff,ee,xx)); r,_=evaluate(core,prep,mode,params,scale,cost,dates,stop_bps,take_bps)
    assert len(ff)==r['fills'] and len(ee)==r['episodes']
    np.testing.assert_allclose(ff.fee.sum() if len(ff) else 0,r['fees'],atol=.01)
    np.testing.assert_allclose(ee.net.sum() if len(ee) else 0,1e6*r['total_return'],atol=.01)
    if len(xx): np.testing.assert_allclose(xx.equity.iloc[-1],1e6*(1+r['total_return']),atol=.01)
    if len(ff):
        assert (ff.groupby('day').qty_after.last()==0).all()
        daily=q.drop_duplicates('day').set_index('day')
        for field in clock.COLUMNS:
            ff[field]=ff.day.map(daily[field])
        ff['exposure_after']=ff.qty_after*ff.price/ff.equity; ff['at_or_after_23']=ff.ts.dt.tz_convert('Europe/Moscow').dt.hour>=23
    if len(ee):
        ee['duration_sec']=(ee.exit_ts-ee.entry_ts).dt.total_seconds(); ee['return_pct']=100*ee.net/ee.initial_equity; ee['side']=ee.side.map({1:'long',-1:'short'})
        assert (ee.duration_sec>=0).all() and (ee.entry_ts.dt.tz_convert('Europe/Moscow').dt.date==ee.exit_ts.dt.tz_convert('Europe/Moscow').dt.date).all()
    return r,ff,ee,xx

def eligible(r,min_fills=20,min_days=3):
    return np.isfinite(r['total_return']) and r['fills']>=min_fills and r['traded_days']>=min_days

def choose_policy(core,prep,dates,cost=6.,trials=12,seed=13,min_fills=20,min_days=3,barriers=False,objective='sortino',space=None):
    """Only A passed to this function. Same Mark 6.4 policy space; optional SL/TP experiment."""
    scale=max(float(prep[1]['signal_q90']),1e-9); all_rows=[]
    def val(r): return float(r['objective'] if objective=='sortino' else r['total_return'])
    space=space or {}
    axes=dict(threshold=(.05,3.),fractional=(.05,1.5),decay=(.25,2.),edge=(0.,12.),risk=(.1,10.))
    steps=space.get('steps',[.1,.25,.5])
    utility_steps=space.get('utility_steps',[.1,.25,.5,1.])
    bands=space.get('bands',[0.,.1,.25])
    axes.update({k:space[k] for k in axes if k in space})
    modes=space.get("modes",MODES)
    if (not modes or set(modes)-set(MODES) or len(set(modes))!=len(modes)
        or not steps or not utility_steps or not bands or min(steps+utility_steps)<=0 or min(bands)<0
        or max(steps+utility_steps+bands)>1 or any(len(v)!=2 or v[1]<v[0] or v[0]<0 or
            (key!='edge' and v[0]==0) for key,v in axes.items())):
        raise ValueError("Проверьте диапазоны и режимы торговой политики")
    for i,mode in enumerate(MODES):
        if mode not in modes: continue
        st=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed+i,n_startup_trials=4))
        if mode in ['timed','reverse','close_only']: seeds=[dict(threshold=x) for x in [.75,1.25,1.803156924576454,1.9461425419468603]]
        elif mode in ['latest','active']: seeds=[dict(threshold=x,step=.1,band=0.,**({'decay':1.} if mode=='active' else {})) for x in [.1,.5,1.]]
        else: seeds=[dict(step=.1,band=0.,edge=x,risk=.1) for x in [0.,2.,6.,8.]]
        thr=axes['fractional' if mode in ('active','latest') else 'threshold']
        grid=utility_steps if mode=='utility' else steps
        # Стартовые точки должны лежать внутри выбранной области поиска.
        limits=dict(axes,threshold=thr)
        seeds=[p for p in seeds if all(limits[k][0]<=v<=limits[k][1] for k,v in p.items() if k in limits)
               and p.get("step",grid[0]) in grid and p.get("band",bands[0]) in bands]
        for p in seeds[:trials]: st.enqueue_trial(p|({'stop_bps':0.,'take_bps':0.} if barriers else {}))
        def obj(t):
            if mode in ['timed','reverse','close_only']: p=dict(threshold=t.suggest_float('threshold',*thr,log=True))
            elif mode in ['latest','active']:
                p=dict(threshold=t.suggest_float('threshold',*thr,log=True),step=t.suggest_categorical('step',grid),band=t.suggest_categorical('band',bands))
                if mode=='active': p['decay']=t.suggest_float('decay',*axes['decay'],log=True)
            else: p=dict(step=t.suggest_categorical('step',grid),band=t.suggest_categorical('band',bands),edge=t.suggest_float('edge',*axes['edge']),risk=t.suggest_float('risk',*axes['risk'],log=True))
            sl=t.suggest_categorical('stop_bps',[0.,20.,40.,80.,160.]) if barriers else 0.
            tp=t.suggest_categorical('take_bps',[0.,20.,40.,80.,160.,320.]) if barriers else 0.
            r,_=evaluate(core,prep,mode,p,scale,cost,dates,sl,tp)
            if not eligible(r,min_fills,min_days): raise optuna.TrialPruned('Insufficient activity')
            all_rows.append((val(r),mode,p,sl,tp,r)); return val(r)
        st.optimize(obj,n_trials=trials)
    good=[x for x in all_rows if x[5]['total_return']>0]
    if not good:
        r,_=evaluate(core,prep,'flat',{},scale,cost,dates); return dict(mode='flat',params={},scale=scale,stop_bps=0.,take_bps=0.),r
    _,mode,p,sl,tp,r=max(good,key=lambda x:x[0]); return dict(mode=mode,params=p,scale=scale,stop_bps=sl,take_bps=tp),r

def score_policy(core,prep,policy,cost,dates,keep_daily=False):
    return evaluate(core,prep,policy['mode'],policy['params'],policy['scale'],cost,dates,policy.get('stop_bps',0.),policy.get('take_bps',0.),keep_daily)

def cutoff_forecasts(f,raw):
    """Independent verification of the same closing tape, never a pre-cutoff fallback."""
    blocks=[]; diagnostics=[]
    clock.preflight(raw, f.day.unique())
    for day,g in f.groupby('day',sort=False):
        t,p,*_=raw[day]
        z=clock.attach(g.copy(),t,p,day)
        end=z.eod_ts.iloc[0]
        diagnostics.append(dict(day=day,close_ts=end,delay_sec=(end-z.eod_at.iloc[0]).total_seconds(),last_before_proxy=False,exit_rule=z.eod_rule.iloc[0],exit_index=int(z.eod_index.iloc[0])))
        blocks.append(z[z.ts.lt(z.eod_at)&z.entry_ts.lt(z.eod_at)].copy())
    return pd.concat(blocks,ignore_index=True) if blocks else f.iloc[:0].copy(),pd.DataFrame(diagnostics)
