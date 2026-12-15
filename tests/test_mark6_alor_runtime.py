"""Regression tests for live queue watermark and latency diagnostics; no network."""
from types import SimpleNamespace
from threading import Event
import pytest
from src.agents.executor import alor_tape as a
from test_mark6_alor_tape import BASE, DAY, NS, row


def tape_at(monkeypatch, tmp_path, initial):
    now=[initial]
    monkeypatch.setattr(a,'Alor',lambda token:SimpleNamespace(session=SimpleNamespace(close=lambda:None)))
    monkeypatch.setattr(a,'read_cfg',lambda root:{'ALOR_REFRESH_TOKEN':'dummy'})
    tape=a.AlorTape(tmp_path,'GAZP',DAY,SimpleNamespace(now=lambda:now[0],offset_ms=0.,uncertainty_ns=0),25,Event())
    tape.thread=object(); tape.initialized=True
    return tape,now


def test_release_watermark_frozen_before_processing_queue(monkeypatch,tmp_path):
    # The first read begins before the second can be sealed. A second trade arrives
    # during processing, while wall time crosses the seal boundary. Old code would
    # seal only the first trade, then incorrectly halt on the second read.
    tape,now=tape_at(monkeypatch,tmp_path,BASE+NS+a.GRACE_NS-10_000_000)
    r1=row(1,800_000_000);r2=row(2,900_000_000)
    tape.queue.append(r1)
    add=tape.buffer.add
    def interleave(r):
        add(r)
        if r is r1:
            with tape.cv:
                tape.queue.append(r2)
            now[0]+=20_000_000
    monkeypatch.setattr(tape.buffer,'add',interleave)
    assert tape.read(DAY).empty
    assert tape.buffer.closed_before is None
    z=tape.read(DAY)
    assert z.tradeno.tolist()==[r1['tradeno'],r2['tradeno']]
    assert tape.buffer.closed_before==BASE+NS


def test_default_grace_accepts_delayed_trade_but_not_unbounded():
    b=a.SecondBuffer(DAY);r1=row(1,800_000_000);r2=row(2,990_000_000)
    b.add(r1)
    assert b.release(BASE+NS+300_000_000).empty
    b.add(r2)
    assert len(b.release(BASE+NS+a.GRACE_NS))==2
    r3=row(3,950_000_000);r3['received_ns']=BASE+NS+700_000_000
    with pytest.raises(a.AlorIntegrityError,match='Late ALOR trade'):b.add(r3)
    assert b.late_trade['tradeno']==r3['tradeno']
    assert b.late_trade['wire_age_ms']==750.
    assert b.late_trade['release_cutoff_ns']==BASE+NS+a.GRACE_NS
    assert b.late_trade['released_before_ns']==BASE+NS


def test_idle_market_distinct_from_backlog(monkeypatch,tmp_path):
    tape,now=tape_at(monkeypatch,tmp_path,BASE+26*NS)
    tape.processed_exchange_ns=BASE+NS
    tape.latest_live_ns=BASE+NS
    tape.latest_live_received_ns=BASE+NS+40_000_000
    tape.last_wire_age_ms=40.
    v=tape.telemetry()
    assert v['alor_last_trade_age_seconds']==25.
    assert v['alor_backlog_seconds']==0.
    assert v['alor_queued_trades']==v['alor_pending_trades']==0
    assert v['wire_age_ms']==40.
    tape.latest_live_ns=BASE+25*NS
    tape.queue.append(row(2,25*NS))
    v=tape.telemetry()
    assert v['alor_last_trade_age_seconds']==1.
    assert v['alor_backlog_seconds']==24.
    assert v['alor_queued_trades']==1


def test_batch_wait_uses_corrected_receive_not_snapshot_age(monkeypatch,tmp_path):
    tape,now=tape_at(monkeypatch,tmp_path,BASE+NS+a.GRACE_NS)
    snapshot=row(1,-100*NS);snapshot['is_live']=False
    live=row(2,900_000_000)
    tape.queue.extend([snapshot,live]);tape.latest_live_ns=live['t']
    tape.latest_live_received_ns=live['received_ns']
    assert len(tape.read(DAY))==2
    assert tape.telemetry()['alor_batch_queue_ms']==580.
    assert tape.telemetry()['alor_backlog_seconds']==0.
