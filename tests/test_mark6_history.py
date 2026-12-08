import json
import numpy as np
import pandas as pd
import pytest
from live.mark6_history import History,read_events,fills_csv,session_stats
from src.agents.executor.sizing import PaperPosition

def test_raw_exact_and_append(tmp_path):
    p=tmp_path/'a.jsonl';h=History(p)
    z=pd.DataFrame(dict(day=['2026-12-06']*2,t=[1796550000000000001]*2,tradeno=[2**53+1,2**53+2],price=[100.,101.],quantity=[1.,2.],s=[1,-1]))
    h.tape(z,1796550000000000100,armed=False,cutover_ns=0)
    row=list(read_events(p))[0];assert row['rows'][0][2]==2**53+1 and row['rows'][1][1]==1796550000000000001
    History(p).write(dict(kind='decision',target=0.));assert len(list(read_events(p)))==2
    with p.open('a') as f:f.write('{')
    assert len(list(read_events(p)))==2

def test_full_csv_not_limited(tmp_path):
    p=tmp_path/'a.jsonl';h=History(p);h.write(dict(kind='decision',target=0.))
    for i in range(250):h.write(dict(kind='paper_fill',ts=str(i),price=100.))
    from io import BytesIO
    assert len(pd.read_csv(BytesIO(fills_csv(p))))==250

def test_daily_pnl_long_short_and_fees():
    b=PaperPosition(10000.,10,.0003);b.apply(1.,100.,1);b.price=110.
    a=session_stats(b,10000.,0,0.);assert a['session_fills']==1;assert a['session_pnl']==pytest.approx(900-2.7)
    b.apply(-1.,110.,2);assert b.lots<0;b.price=100.;assert session_stats(b,10000.,0,0.)['session_pnl']>a['session_pnl']
    base=b.equity();n=len(b.fills);fees=b.fees;assert session_stats(b,base,n,fees)==dict(session_pnl=0.,session_pnl_pct=0.,session_fills=0,session_fees=0.)

@pytest.mark.parametrize('age,expected,filled',[(1,'FILLED',True),(12,'STALE_SIGNAL',False)])
def test_worker_records_actual_outcome(tmp_path,monkeypatch,age,expected,filled):
    import sys,types
    from datetime import datetime
    from live import mark6_engine as e
    from src.agents.executor.policy import Forecast
    dt=datetime(2026,12,6,12,tzinfo=e.MSK);ns=pd.Timestamp(dt).value
    class Clock:
        @staticmethod
        def now(tz):return dt
    monkeypatch.setattr(e,'datetime',Clock);monkeypatch.setattr(e,'now_ns',lambda:ns)
    mod=types.ModuleType('src.data.providers.algopack_provider')
    class Provider:
        def __init__(self,**kw):pass
        def close(self):pass
    mod.AlgoPackProvider=Provider;monkeypatch.setitem(sys.modules,mod.__name__,mod)
    class B:
        w=25;h=140.;meta=dict(run_id='mock',policy='utility',research_roundtrip_bps=6.,max_entry_wait_seconds=5.)
    monkeypatch.setattr(e,'Bundle',lambda p:B());monkeypatch.setattr(e,'lot_size',lambda t:10)
    monkeypatch.setattr(e,'warm_history',lambda *a:([pd.DataFrame({'tfi':[1.],'activity':[2.],'move':[3.]})]*5,['2026-12-01']*5))
    z=pd.DataFrame(dict(day=['2026-12-06'],t=[ns-100000000],tradeno=[123],price=[100.],quantity=[1.],s=[1]))
    class Tape:
        def __init__(self,*a):self.last=(np.int64(z.t.iloc[0]),123);self.n=0
        def read(self,day):self.n+=1;return z.assign(tradeno=[123+self.n])
    monkeypatch.setattr(e,'Tape',Tape)
    class Strategy:
        def __init__(self,*a):self.reference=types.SimpleNamespace(intended=1.,equity=10000.);self.decisions=0;self.count=np.int64(0)
        def push(self,raw,armed,cutover=0):
            if not armed:return []
            self.decisions+=1;self.count+=np.int64(len(raw))
            return [(Forecast(ns-age*e.NS,100.,.1,.2,.7,10.),ns-age*e.NS+1,100.,1.)]
    monkeypatch.setattr(e,'Strategy',Strategy)
    w=e.Worker(tmp_path,'GAZP','dummy',10000.)
    original=w.publish
    def publish(**kw):
        original(**kw)
        if 'session_fills' in kw:w.stop_event.set()
    w.publish=publish;w.run();v=w.snapshot()
    assert v['state']=='STOPPED' and v['execution_status']==expected
    assert bool(v['lots'])==filled and v['session_fills']==int(filled)
    rows=list(read_events(w.logpath));assert len([r for r in rows if r['kind']=='raw_batch'])==2
    decision=next(r for r in rows if r['kind']=='decision');assert decision['signal_age_seconds']==age and decision['paper_eligible']==filled
    assert len(list(read_events(w.logpath,'paper_fill')))==int(filled)


def test_numpy_telemetry_roundtrip(tmp_path):
    path=tmp_path/'numpy.jsonl'; h=History(path)
    n=2**53+1; ts=1796550000000000001
    h.write(dict(kind='poll',raw_count=np.int64(123),observed_ns=np.int64(ts),
                 nested=dict(tradeno=np.uint64(n),flag=np.bool_(True),
                             p=np.float32(.25), missing=[np.nan,np.inf,-np.inf,pd.NA,pd.NaT]),
                 array=np.array([n,n+1],dtype=np.int64),stamp=pd.Timestamp(ts,unit='ns',tz='UTC')))
    row=next(read_events(path)); assert row['raw_count']==123 and type(row['raw_count']) is int
    assert row['observed_ns']==ts and row['nested']['tradeno']==n
    assert row['nested']['flag'] is True and row['nested']['p']==.25
    assert row['nested']['missing']==[None]*5 and row['array']==[n,n+1]
    assert pd.Timestamp(row['stamp']).value==ts
    assert 'NaN' not in path.read_text() and 'Infinity' not in path.read_text()


def test_invalid_telemetry_does_not_append_partial_line(tmp_path):
    path=tmp_path/'bad.jsonl';h=History(path);h.write(dict(kind='poll',raw_count=np.int64(1)))
    old=path.read_bytes()
    with pytest.raises(TypeError):h.write(dict(kind='bad',value=object()))
    assert path.read_bytes()==old
