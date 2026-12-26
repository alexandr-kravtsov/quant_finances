"""Shared Execution Mark 3.2 engine; identical during scale selection and final evaluation."""
import numpy as np
import pandas as pd
from numba import njit
MAX_ENTRY_WAIT=5.
MIN_FILLS_REPORT=10
# Подготовка массива событий: фильтры только по факту исполнения, не по будущей доходности.
# При нескольких сигналах до одной следующей сделки берём последний известный сигнал.
from src.tradeflow import session_clock as clock
from research.tradeflow.mark_6 import execution_core_mark_6_4 as shared
prepare, active_average, MODENO, FIELDS = shared.prepare, shared.active_average, shared.MODENO, shared.FIELDS

def engine(*args, **kwargs):
    return shared.engine(*args, **kwargs)[0]

def simulate(data,mode,scale=1.,threshold=.1,step=.5,band=0.,edge=0.,risk=1.,decay=1.,cost=8):
    result=shared.simulate(data,mode,scale,threshold,step,band,edge,risk,decay,cost)[0]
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
    clock.attach(z,[clock.cutoff_ns('2026-01-01')]*2,[100.]*2)
    a,d=prepare(z,max_wait=10.); assert len(a[0])==2 and abs(a[4][0]-.4)<1e-10,(a,d)
    a,d=prepare(z,max_wait=5.); assert len(a[0])==1 and d['eligible_events']==1,(a,d)
    print('Execution unit tests OK')
