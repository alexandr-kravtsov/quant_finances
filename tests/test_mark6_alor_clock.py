"""Deterministic PAPER clock tests. Never call external NTP/ALOR or place orders."""
from types import SimpleNamespace
from threading import Event
from concurrent.futures import ThreadPoolExecutor
import pytest
from src.agents.executor import alor_tape as a
from live import mark6_engine as e

NS=1_000_000_000


def ntp_offline(host):
    raise TimeoutError('simulated UDP timeout')


def test_two_ntp_hosts_do_not_need_https(monkeypatch):
    monkeypatch.setattr(a,'ntp_query',lambda h:{'local_minus_ntp_ms':3326. if 'windows' in h else 3328.,'rtt_ms':30.})
    monkeypatch.setattr(a,'alor_clock_interval',lambda root:pytest.fail('Unnecessary HTTPS call'))
    c=a.PaperClock()
    assert c.source=='NTP' and c.offset_ms==3327.
    assert c.uncertainty_ms==26. and len(c.ntp_hosts)==2


def fake_https(monkeypatch,offset_ms=3326.0,status=200,phase_advance=True):
    """Simulate a server floor(UTC seconds) sampled at the middle of RTT."""
    utc0=1796835123*NS+170_000_000
    delta=[0]; closed=[]; calls=[]
    monkeypatch.setattr(a.time,'time_ns',lambda:utc0+int(offset_ms*1e6)+delta[0])
    monkeypatch.setattr(a.time,'monotonic_ns',lambda:delta[0])
    monkeypatch.setattr(a.time,'monotonic',lambda:delta[0]/NS)
    monkeypatch.setattr(a.time,'sleep',lambda sec:delta.__setitem__(0,delta[0]+(int(sec*NS) if phase_advance else 980_000_000)))
    monkeypatch.setattr(a,'read_cfg',lambda root:{'ALOR_REFRESH_TOKEN':'dummy'})
    class Session:
        def get(self,url,**kwargs):
            calls.append((url,kwargs));delta[0]+=10_000_000
            sec=(utc0+delta[0])//NS;delta[0]+=10_000_000
            return SimpleNamespace(status_code=status,json=lambda:sec)
        def close(self):closed.append(True)
    monkeypatch.setattr(a,'Alor',lambda token:SimpleNamespace(access=lambda:'dummy-access',session=Session()))
    return delta,closed,calls


def test_no_ntp_uses_actual_https_interval(monkeypatch,tmp_path):
    delta,closed,calls=fake_https(monkeypatch)
    monkeypatch.setattr(a,'ntp_query',ntp_offline)
    c=a.PaperClock(tmp_path)
    assert c.source=='ALOR_HTTPS' and c.ntp_hosts==[] and c.https_samples>=5
    assert abs(c.offset_ms-3326.)<=c.uncertainty_ms<=200.
    assert abs((a.time.time_ns()-c.now())/1e6-3326.)<=c.uncertainty_ms
    assert closed==[True] and len(calls)>=5
    assert all(url==a.API+'/md/v2/time' and opts['allow_redirects'] is False for url,opts in calls)
    delta[0]+=NS
    assert abs((a.time.time_ns()-c.now())/1e6-3326.)<=c.uncertainty_ms


def test_one_ntp_corroborated_by_https(monkeypatch,tmp_path):
    def query(h):
        if 'google' in h:return ntp_offline(h)
        return {'local_minus_ntp_ms':3326.,'rtt_ms':40.}
    monkeypatch.setattr(a,'ntp_query',query)
    monkeypatch.setattr(a,'alor_clock_interval',lambda root:(3200.,3400.,6))
    c=a.PaperClock(tmp_path)
    assert c.source=='NTP+ALOR_HTTPS' and c.ntp_hosts==['time.windows.com']
    assert c.offset_ms==3326. and c.uncertainty_ms==30.


def test_disagreeing_ntp_not_averaged(monkeypatch,tmp_path):
    monkeypatch.setattr(a,'ntp_query',lambda h:{'local_minus_ntp_ms':0. if 'windows' in h else 3326.,'rtt_ms':30.})
    monkeypatch.setattr(a,'alor_clock_interval',lambda root:(3250.,3400.,8))
    c=a.PaperClock(tmp_path)
    assert c.source=='NTP+ALOR_HTTPS' and c.offset_ms==3326.
    assert c.uncertainty_ms==25.


def test_no_valid_clock_still_halts_with_reason(monkeypatch,tmp_path):
    monkeypatch.setattr(a,'ntp_query',ntp_offline)
    _,closed,_=fake_https(monkeypatch,status=403)
    with pytest.raises(a.AlorIntegrityError,match=r'NTP unavailable/inconsistent .*HTTPS fallback failed: ALOR HTTPS time authorization HTTP 403'):
        a.PaperClock(tmp_path)
    assert closed==[True]


def test_imprecise_https_clock_rejected(monkeypatch,tmp_path):
    monkeypatch.setattr(a,'ntp_query',ntp_offline)
    # All requests land at the same second phase. The bound never narrows.
    _,closed,_=fake_https(monkeypatch,phase_advance=False)
    with pytest.raises(a.AlorIntegrityError,match='uncertainty too large'):
        a.PaperClock(tmp_path)
    assert closed==[True]


def test_clock_jump_not_ignored(monkeypatch,tmp_path):
    monkeypatch.setattr(a,'ntp_query',ntp_offline)
    fake_https(monkeypatch)
    c=a.PaperClock(tmp_path)
    old=a.time.time_ns
    monkeypatch.setattr(a.time,'time_ns',lambda:old()+NS)
    with pytest.raises(a.AlorIntegrityError,match='Local clock changed during PAPER'):
        c.now()


def test_buffer_uses_earliest_time_and_freshness_uses_both_bounds(monkeypatch,tmp_path):
    base=1796835600*NS; clock=[base+NS+250_000_000]
    class Clock:
        offset_ms=0.;uncertainty_ms=100.;uncertainty_ns=100_000_000
        def now(self):return clock[0]
    monkeypatch.setattr(a,'Alor',lambda token:SimpleNamespace(session=SimpleNamespace(close=lambda:None)))
    monkeypatch.setattr(a,'read_cfg',lambda _: {'ALOR_REFRESH_TOKEN':'dummy'})
    tape=a.AlorTape(tmp_path,'GAZP','2026-12-09',Clock(),25,Event())
    tape.thread=object();tape.initialized=True; tape.buffer.grace_ns=200_000_000
    tape.queue.append(dict(day=tape.day,t=base+900_000_000,tradeno=101,price=100.,quantity=1,s=1))
    assert tape.read(tape.day).empty # earliest UTC has not crossed +200ms grace
    clock[0]+=50_000_000
    assert len(tape.read(tape.day))==1
    assert e.paper_fresh_bounded(base+4*NS,base,base+NS,5.,100_000_000)
    assert not e.paper_fresh_bounded(base+4_950_000_000,base,base+NS,5.,100_000_000)
    assert not e.paper_fresh_bounded(base+50_000_000,base,base,5.,100_000_000)
    assert not e.paper_fresh_bounded(base+NS,base,None,5.,100_000_000)


def test_shared_calibration_once_for_all_workers(monkeypatch,tmp_path):
    calls=[];c=object()
    def clock(root):calls.append(root);return c
    monkeypatch.setattr(a,'PaperClock',clock)
    engine=e.Mark6Engine(tmp_path,{'GAZP':'x','ROSN':'y'},10000.,source='alor')
    with ThreadPoolExecutor(max_workers=2) as pool:
        vals=list(pool.map(lambda w:w.clock_provider(),engine.workers.values()))
    assert vals==[c,c] and calls==[tmp_path]


def test_failed_shared_calibration_is_not_repeated(monkeypatch,tmp_path):
    calls=[]
    def fail(root):calls.append(root);raise a.AlorIntegrityError('no clock')
    monkeypatch.setattr(a,'PaperClock',fail)
    engine=e.Mark6Engine(tmp_path,{'GAZP':'x','ROSN':'y'},10000.,source='alor')
    for w in engine.workers.values():
        with pytest.raises(a.AlorIntegrityError,match='no clock'):w.clock_provider()
    assert calls==[tmp_path]
