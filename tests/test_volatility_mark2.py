"""Run from repo root: python -m pytest tests/test_volatility_mark2.py -q."""
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from src.agents.volatility.replay import kernel,run,prepare_replay,assert_parity,meta_features,meta_prob,RCOLS,DEFAULT
from src.agents.volatility.forecast import build_day,intervals,purged,probability_targets
from src.agents.volatility.study import block_bootstrap,retention,pareto,proposal_dataset,train_meta
from src.agents.volatility.data import NS


def toy(prices=(100.,110.,100.),signals=(1.,-1.,-1.),last=None,mode=1,params=None):
    p=np.asarray(prices,float); s=np.asarray(signals,float); n=len(p); t=pd.date_range('2026-01-01 10:00',periods=n,freq='5s',tz='UTC'); h=60.
    q=pd.DataFrame(dict(day='2026-01-01',ts=t,entry_ts=t+pd.Timedelta(seconds=1),session_end=t[-1]+pd.Timedelta(seconds=5),entry_price=p,last_price=p[-1] if last is None else last,p_up=(s+1)/2,p_down=(1-s)/2,p_flat=0.,mu_bps=s*20,h=h,regime=0,kmeans=0,dbscan=0,pred_rv=16.,prob_long=.8,prob_short=.8,pred_abs=15.))
    ts=np.arange(n,dtype=float)*5; arr=(ts,ts+1,p,np.array([q.last_price.iloc[0]],float),s,s*20,np.array([0,n],np.int64),h)
    X=q[['p_down','p_flat','p_up','mu_bps','pred_rv','prob_long','prob_short','pred_abs']].to_numpy(float)
    from src.agents.volatility.replay import DEFAULT
    core=SimpleNamespace(daily_metrics=lambda r,d:dict(total_return=np.prod(1+r)-1,sharpe=np.nan,sortino=np.nan))
    b=dict(cfg=dict(scale=1.,params=params or {},mode='reverse'),core=core,ticker='TOY')
    return dict(b=b,period='test',q=q,arr=arr,diag=dict(eligible_dates=['2026-01-01'],raw_events=n),X=X,mode=mode,scores=s,p=DEFAULT|(params or {}),dates=['2026-01-01'])

def test_exact_roundtrip_and_short():
    m,d,f,e,_=run(toy([100,100,100],[1,1,1]),8.,detail=True)
    assert m['fills']==2 and m['episodes']==1
    assert m['total_return']==pytest.approx(-.0008)
    assert f.fee.sum()==pytest.approx(800.) and e.net.sum()==pytest.approx(-800.)
    for p,s in [([100,110,110],[1,1,1]),([100,90,90],[-1,-1,-1])]:
        m,*_=run(toy(p,s),0.); assert m['total_return']==pytest.approx(.1)

def test_reversal_and_denied_signal_keeps_position():
    c=toy([100,100,100],[1,-1,-1]); c['X'][1:,6]=.1
    m,d,f,e,ev=run(c,8.,detail=True); assert m['fills']==3 and m['episodes']==2
    assert f.action.tolist()==['entry','reverse','day_end']
    assert e.fees.sum()==pytest.approx(f.fee.sum()); assert e.net.sum()==pytest.approx(m['net'])
    m,d,f,e,ev=run(c,8.,overlay=4,cut=.5,detail=True)
    assert f.action.tolist()==['entry','day_end']; assert e.side.tolist()==['long']; assert ev.rejected.sum()==2
    m,d,f,e,ev=run(c,8.,overlay=4,cut=.5,deny=1,detail=True)
    assert f.action.tolist()==['entry','close']; assert m['episodes']==1
    m,d,f,e,ev=run(c,8.,overlay=4,cut=.5,deny=2,detail=True)
    assert f.action.tolist()==['entry','reduce','day_end']; assert m['episodes']==1

def test_sizing_zero_is_identity_and_partial_accounting():
    c=toy([100,103,101,102],[.4,.8,.2,-.8],mode=3,params={'step':.2,'threshold':0.,'band':0.})
    m,d,f,e,_=run(c,6.,detail=True)
    n,*_=run(c,6.,overlay=6,cut=0.,ref=1.)
    assert m['total_return']==pytest.approx(n['total_return']); assert m['fills']==n['fills']
    assert f.realized_gross.sum()==pytest.approx(m['gross']); assert f.net_cash_contribution.sum()==pytest.approx(m['net'])
    assert 'increase' in f.action.tolist() and 'reduce' in f.action.tolist()

def test_timed_exit_and_day_end_not_blocked():
    c=toy([100,101,102,103],[1,1,1,1],mode=0); a=list(c['arr']); a[-1]=5.; c['arr']=tuple(a)
    c['X'][1:,5]=0.
    m,d,f,e,ev=run(c,6.,overlay=4,cut=.5,detail=True)
    assert f.action.tolist()==['entry','close']; assert ev.mandatory.sum()>=1
    assert f.qty_after.iloc[-1]==0

def raw_fixture():
    base=pd.Timestamp('2026-01-01 10:00:00',tz='UTC').value
    t=base+np.array([0,0,1,3,5,6,8,10,12,15,20,25,30,35])*NS
    p=np.array([100,100.1,100.2,100.3,100.5,100.6,100.8,101.,101.2,101.5,102,102.5,103,103.5]); dt=base+np.array([0,5,10,15,20,25,30])*NS
    i=np.searchsorted(t,dt,'right')-1; e=np.searchsorted(t,dt,'right'); g=pd.DataFrame(dict(ts=pd.to_datetime(dt,unit='ns',utc=True),entry_ts=pd.to_datetime(t[e],unit='ns',utc=True),entry_price=p[e],session_end=pd.Timestamp(t[-1],unit='ns',tz='UTC'),price=p[i],last_price=p[-1],day='2026-01-01',period='train'))
    return g,t,p

def test_future_target_and_causal_features():
    g,t,p=raw_fixture(); z=build_day(g,t,p,5,2,5,5,5)
    e=np.searchsorted(t,pd.Timestamp(g.ts.iloc[1]).value,'right'); j=np.searchsorted(t,t[e]+5*NS,'left')
    assert z.target_start.iloc[1]==pd.Timestamp(t[e],unit='ns',tz='UTC')
    assert z.target_end.iloc[1]==pd.Timestamp(t[j],unit='ns',tz='UTC')
    assert z.future_ret_bps.iloc[1]==pytest.approx(1e4*(p[j]/p[e]-1))
    assert z.future_event_rv.iloc[1]==pytest.approx(np.sum(np.diff(1e4*np.log(p[e:j+1]))**2))
    # Alter only prices strictly after decision and reconstruct required raw/entry metadata.
    p2=p.copy(); p2[t>pd.Timestamp(g.ts.iloc[2]).value]*=1.1; g2=g.copy(); i=np.searchsorted(t,pd.to_datetime(g.ts).astype('int64'),'right')-1; ei=np.searchsorted(t,pd.to_datetime(g.ts).astype('int64'),'right'); g2.price=p2[i]; g2.entry_price=p2[ei]; g2.last_price=p2[-1]
    y=build_day(g2,t,p2,5,2,5,5,5)
    cols=[c for c in z if c.startswith(('past_','ewma_','clock_'))]; np.testing.assert_allclose(z.loc[:2,cols],y.loc[:2,cols],equal_nan=True)
    assert pd.isna(z.target_end.iloc[-1])

def test_purge_and_cost_labels():
    t=pd.date_range('2026-01-01',periods=4,freq='D',tz='UTC'); z=pd.DataFrame(dict(ts=t,period=['train','train','validation_a','test'],target_end=[t[1],t[2],t[3],pd.NaT])); assert purged(z,'train','validation_a').tolist()==[True,False,False,False]
    y=probability_targets(pd.Series([6.,7.,-7.,0.]),6.); assert y['prob_long'].tolist()==[False,True,False,False] and y['prob_short'].tolist()==[False,False,True,False]

def test_bootstrap_pareto():
    d=pd.DataFrame(dict(day=['a','b','c','d'],**{'return':[.01,-.02,0,.03]},net=[100,-200,0,300],episodes=[1,1,0,1])); ci=block_bootstrap(d,d,n=30,block=2)
    assert ci['incremental_return_ci_low']==pytest.approx(0.) and ci['incremental_expectancy_ci_high']==pytest.approx(0.)
    f=pd.DataFrame(dict(expectancy=[1,2],total_return=[.1,.2],drawdown=[-.2,-.1],fill_retention=[.5,.7])); assert pareto(f).tolist()==[False,True]

def test_real_core_parity_if_available():
    core=pytest.importorskip('research.tradeflow.mark_6.execution_core_mark_6_4')
    t=pd.date_range('2026-01-01 10:00',periods=8,freq='5s',tz='UTC'); p=np.array([100,102,101,99,103,100,104,102.]); s=np.array([.4,.8,-.4,-.9,.05,.6,-.7,.3]); f=pd.DataFrame(dict(day='2026-01-01',ts=t,entry_ts=t+pd.Timedelta(seconds=1),session_end=t[-1]+pd.Timedelta(seconds=8),entry_price=p,last_price=101.,p_up=(s+1)/2,p_down=(1-s)/2,p_flat=0.,mu_bps=s*40,h=15.,period='test'))
    core.clock.attach(f,[core.clock.cutoff_ns('2026-01-01')]*2,[101.]*2)
    for mode in core.MODENO:
        params={'step':.25,'band':.1,'risk':.5,'edge':2.} if mode=='utility' else {}
        b=dict(core=core,ticker='TOY',cfg=dict(mode=mode,params=params,scale=1.),wait=5.,forecasts=f,dates={'test':['2026-01-01','2026-01-02']})
        c=prepare_replay(b,'test')
        for cost in (0.,6.,12.):
            m,d,*_=run(c,cost,detail=True); assert_parity(c,m,d,cost,published=False)
