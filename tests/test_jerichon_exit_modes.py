"""Проверки двух правил на одной и той же ленте без заявок и сетевых запросов."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tradeflow import session_clock as clock, mark7_execution
from research.tradeflow.mark_6 import execution_core_mark_6_4 as core
from research.execution.mark_3 import execution_core_mark_3 as old
from src.agents.tradeflow import mark8_replay as m8
from src.agents.tradeflow.mark8_rank import HOME, load
from src.agents.volatility import data as vol
from src.agents.risk_manager.inputs import baseline
from src.agents.tradeflow.recheck_sessions import coverage

DAY="2026-11-11"
NS=clock.NS
CUT=clock.cutoff_ns(DAY,"21:00")


def tape(truncated=False):
    # Предпоследний тик в группе одинаковых времён — второй из трёх.
    t=CUT+np.array([-6,-5,-4,-3,-3,-3, 3, 7, 8, 8, 8],dtype="int64")*NS
    p=np.array([100.,100.,105.,109.,102.,99.,101.,110.,92.,98.,88.])
    return (t[:6],p[:6]) if truncated else (t,p)


def frame(t,p):
    ts=pd.to_datetime(t[[0,2]],unit="ns",utc=True)
    return clock.attach(pd.DataFrame(dict(day=DAY,ts=ts,entry_ts=ts+pd.Timedelta(seconds=1),
            price=p[[0,2]],entry_price=p[[1,3]],last_price=p[-1],
            session_end=pd.Timestamp(int(t[-1]),unit="ns",tz="UTC"),p_up=0.,p_down=1.,
            p_flat=0.,mu_bps=-20.,h=15)),t,p)


@pytest.mark.parametrize("key,short,index,reason",[
    ("penultimate",False,9,"penultimate"),("penultimate",True,4,"penultimate"),
    ("at21",False,6,"at21"),("at21",True,4,"fallback")])
def test_same_trade_all_paths(monkeypatch,key,short,index,reason):
    monkeypatch.setenv("JERICHON_EXIT_MODE",key)
    t,p=tape(short)
    e=clock.plan(DAY,t,p)
    assert (e.index,e.ts,e.price,e.rule)==(index,t[index],p[index],reason)
    f=frame(t,p)
    assert old.prepare is core.prepare
    q=vol.eligible(f,5.)
    assert q.entry_ts.lt(q.eod_at).all() and len(q)==(1 if short else 2)
    assert q.last_price.eq(e.price).all()
    stat,ff,ee,_=mark7_execution.ledger(core,f,"reverse",{},1.,6.,5.,[DAY])
    assert ff.reason.tolist()==["signal","day_end"]
    assert ff.qty_after.iloc[-1]==0 and ff.ts.iloc[-1].value==t[index]
    assert ff.price.iloc[-1]==p[index] and ff.eod_rule.iloc[-1]==reason
    assert stat["total_return"]==pytest.approx((100.-p[index]-.0003*(100.+p[index]))/100.)
    assert ee.net.sum()==pytest.approx(stat["total_return"]*1e6)
    from test_tradeflow_mark8 import mini
    _,_,pred,c=mini()
    pred=pred.iloc[:1].copy()
    pred["session_date"]=DAY
    pred["decision_ts_ns"]=pred["available_ts_ns"]=t[0]
    c.update(exit_mode=key)
    stream=m8.sessions(pred,{DAY:(t,p)},[DAY],c)
    r=m8.run(stream,c,{"mode":"reverse","entry":1.},"unchanged",6.,10,True)
    assert r.fills.reason.iloc[-1]=="cutoff" and r.fills.exit_rule.iloc[-1]==reason
    assert r.fills.price.iloc[-1]==p[index] and r.fills.filled_ts_ns.iloc[-1]==t[index]
    assert r.days.final_lots.tolist()==[0] and r.metrics["unresolved_days"]==0
    assert r.fills.q_before.iloc[-1]<0 and r.fills.q_after.iloc[-1]==0
    assert r.metrics["net"]==pytest.approx(r.fills.net.sum())
    assert r.metrics["net"]==pytest.approx(r.episodes.net.sum())
    assert (r.metrics["gross"]<0)==(p[index]>100)
    assert coverage({DAY:(t,p)})[key+"_index"].item()==index


def test_exact_cut_no_duplicate_or_future_entry(monkeypatch):
    monkeypatch.setenv("JERICHON_EXIT_MODE","at21")
    t,p=tape()
    t[6:8]=CUT
    assert clock.plan(DAY,t,p).index==6
    f=frame(t,p)
    f.loc[1,"entry_ts"]=pd.Timestamp(CUT,unit="ns",tz="UTC")
    assert len(clock.executable(f))==1
    late=t.copy()
    late[6:]+=3600*NS
    assert clock.plan(DAY,late,p).at==CUT
    assert clock.plan(DAY,late,p).ts==CUT+3600*NS
    with pytest.raises(clock.MissingClose):
        clock.plan(DAY,t[:1],p[:1])
    with pytest.raises(ValueError):
        clock.plan(DAY,t[::-1],p)
    with pytest.raises(clock.MissingClose):
        core.prepare(f.drop(columns=clock.COLUMNS))
    monkeypatch.setenv("JERICHON_EXIT_MODE","penultimate")
    with pytest.raises(clock.MissingClose):
        core.prepare(f)


def test_empty_and_two_rows_cannot_create_fake_fill(monkeypatch):
    monkeypatch.setenv("JERICHON_EXIT_MODE","penultimate")
    t,p=tape()
    with pytest.raises(clock.MissingClose):
        clock.plan(DAY,t[:0],p[:0])
    f=clock.attach(frame(t,p),t[:2],p[:2])
    assert clock.executable(f).empty
    r,ff,ee,_=mark7_execution.ledger(core,f,"reverse",{},1,6.,5.,[DAY])
    assert ff.empty and ee.empty and r["fees"]==0


def test_risk_rejects_wrong_clock_or_altered_fills(tmp_path,monkeypatch):
    monkeypatch.setenv("JERICHON_EXIT_MODE","at21")
    t,p=tape(True)
    e=clock.plan(DAY,t,p)
    z=frame(t,p)
    _,fills,_,_=mark7_execution.ledger(core,z,"reverse",{},1.,6.,5.,[DAY])
    directory=clock.out6(tmp_path,"VTBR")
    audit=directory/"audit"
    audit.mkdir(parents=True)
    cfg={"instruments":["VTBR"],"baseline_vtbr":"old.csv"}
    fills.to_csv(tmp_path/"old.csv",index=False)
    with pytest.raises(FileNotFoundError):
        baseline(tmp_path,cfg)
    path=audit/"test_fills.csv"
    fills.to_csv(path,index=False)
    manifest=dict(ticker="VTBR",run_id="1",session_contract=clock.contract(),selected_trial=2)
    (directory/"manifest.json").write_text(json.dumps(manifest))
    exits={DAY:[str(z.eod_at.iloc[0]),str(z.eod_ts.iloc[0]),e.price,e.rule]}
    proof=dict(manifest,ticker="VTBR",cost=6,period="test",sha256=clock.digest(path),exits=exits)
    (audit/"test_proof.json").write_text(json.dumps(proof))
    assert baseline(tmp_path,cfg)[0].action.tolist()==["OPEN_SHORT","CLOSE"]
    with path.open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError):
        baseline(tmp_path,cfg)
