"""Reproductions of 429, late row, cutover, conflict and parity. Offline only."""
from types import SimpleNamespace
from threading import Event
import numpy as np
import pandas as pd
import pytest
from src.agents.executor import alor_http as http,alor_tape as a
from src.agents.executor.parity import canonical,evaluate,comparison
from live.mark6_engine import cutoff_price_valid
from test_mark6_alor_tape import row,BASE,DAY,NS,fake_bundle


def test_429_retries_same_read_and_shared_cooldown(monkeypatch):
    clock=[100.]; waits=[]; logs=[]
    monkeypatch.setattr(http.time,'monotonic',lambda:clock[0]);monkeypatch.setattr(http.random,'uniform',lambda *a:0.)
    class Stop:
        def is_set(self):return False
        def wait(self,s):waits.append(s);clock[0]+=s;return False
    gate=http.ReadGate(spacing=.5); responses=iter([SimpleNamespace(status_code=429,headers={'Retry-After':'4'}),SimpleNamespace(status_code=200),SimpleNamespace(status_code=200)])
    assert gate.call(lambda:next(responses),Stop(),lambda *x:logs.append(x)).status_code==200
    assert gate.call(lambda:next(responses),Stop()).status_code==200
    assert waits==[0.,4.,.5] and logs==[('HTTP 429',1,4.)]


def test_retry_exhausted_does_not_return_partial(monkeypatch):
    gate=http.ReadGate(attempts=1);r=SimpleNamespace(status_code=429,headers={'Retry-After':'2'})
    with pytest.raises(RuntimeError,match='429'):gate.call(lambda:r)
    assert gate.next_at>http.time.monotonic()


def test_bad_credentials_not_retried():
    gate=http.ReadGate();r=SimpleNamespace(status_code=403);calls=[]
    assert gate.call(lambda:calls.append(1) or r) is r and calls==[1]


def tape(monkeypatch,tmp_path):
    now=[BASE+NS+a.GRACE_NS]
    monkeypatch.setattr(a,'Alor',lambda token:SimpleNamespace(session=SimpleNamespace(close=lambda:None)))
    monkeypatch.setattr(a,'read_cfg',lambda root:{'ALOR_REFRESH_TOKEN':'dummy'})
    t=a.AlorTape(tmp_path,'SMLT',DAY,SimpleNamespace(now=lambda:now[0],offset_ms=0.,uncertainty_ns=0),25,Event())
    t.thread=SimpleNamespace(is_alive=lambda:True);t.initialized=True;t.ack=True
    return t,now


def test_three_second_late_recovery_preserves_entire_batch(monkeypatch,tmp_path):
    t,now=tape(monkeypatch,tmp_path);r1=row(1,100_000_000);late=row(2,200_000_000);r3=row(3,2*NS);t.queue.append(r1)
    assert len(t.read(DAY))==1
    now[0]=BASE+4*NS;late['received_ns']=BASE+3*NS+200_000_000
    t.queue.extend([late,r3]);t.latest_live_ns=r3['t']
    with pytest.raises(a.LateTradeError):t.read(DAY)
    assert t.buffer.late_trade['wire_age_ms']==3000.
    z=t.recover_late();assert z.tradeno.tolist()==[r1['tradeno'],late['tradeno'],r3['tradeno']]
    assert t.recoveries==1 and not t.warm_ready() and t.buffer.grace_ns==a.GRACE_NS
    assert pd.isna(z.loc[0,'received_ns']) and int(z.loc[1,'received_ns'])==late['received_ns']


def test_conflict_after_late_recovery_still_fails(monkeypatch,tmp_path):
    t,now=tape(monkeypatch,tmp_path);r1=row(1,100_000_000);t.queue.append(r1);t.read(DAY)
    now[0]+=4*NS;t.queue.extend([row(2,200_000_000),dict(r1,quantity=99)])
    with pytest.raises(a.LateTradeError):t.read(DAY)
    with pytest.raises(a.AlorIntegrityError,match='Conflicting'):t.recover_late()


def test_disconnect_cannot_recover_from_unknown_gap(monkeypatch,tmp_path):
    t,now=tape(monkeypatch,tmp_path);t.recovery_rows=[row(1,0)];t.error='ConnectionClosed'
    with pytest.raises(a.AlorIntegrityError,match='continuous'):t.recover_late()


def test_cutoff_no_stale_or_future_close():
    assert cutoff_price_valid(BASE+2*NS,BASE+NS,BASE)
    assert not cutoff_price_valid(BASE+2*NS,BASE-1,BASE)
    assert not cutoff_price_valid(BASE+6*NS,BASE,BASE)
    assert not cutoff_price_valid(BASE+NS,BASE+NS,BASE,50_000_000)


def test_floor_parity_all_outputs():
    rows=[row(i,(i//4)*NS+i%4*120_000_000,p=100+i%17*.01,qty=1+i%5,s=1 if i%2 else -1) for i in range(1,800)]
    rows.append(row(801,11*3600*NS))  # 23:00 MSK
    z=canonical(pd.DataFrame(rows),'floor_second');from src.agents.executor.features import reference
    hist=[reference(z)]*5;b=fake_bundle();p=evaluate(b,hist,z,False,chunk=31);q=evaluate(b,hist,z,True,chunk=37);v=comparison(p,q)
    assert v['common_decisions']>0
    assert all(v[k] for k in ['prediction_ts_equal','feature_vectors_equal','regime_labels_equal','probabilities_equal','mu_equal','target_and_reference_trace_equal','reference_metrics_equal'])
