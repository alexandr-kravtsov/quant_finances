"""Сверка календарей и переносимость расчётов на Windows."""
import json
import numpy as np
import pandas as pd
import pytest

from src.agents.tradeflow import mark8_forecast as fore
from src.agents.tradeflow import mark8_rank as rank
from src.agents.volatility import mark3_run as vol
from src.agents.volatility import mark3_replay as replay
from src.tradeflow import session_clock as clock


@pytest.mark.parametrize("exit_mode,hour", [("penultimate","23"),("at21","21")])
def test_windows_seconds(monkeypatch,exit_mode,hour):
    monkeypatch.setenv("JERICHON_EXIT_MODE",exit_mode)
    # На Windows в NumPy 1.x целочисленная последовательность по умолчанию 32-битная.
    arange = np.arange
    def win_range(*args, **kw):
        if len(args)==1 and args[0]==2402:
            kw.setdefault("dtype",np.int32)
        return arange(*args, **kw)
    monkeypatch.setattr(np,"arange",win_range)
    _,tape,folds=vol.synthetic()
    t,_=tape["2025-01-01"]
    assert t.dtype==np.int64 and (np.diff(t)==10**9).all()
    assert pd.Timestamp(t[-1],tz="Europe/Moscow").strftime("%H:%M:%S")==hour+":00:01"
    assert folds[0][1].decision_ts_ns.is_unique


def test_own_calendar_and_missing_source(monkeypatch):
    a={"train":["2026-11-30"],"validation_a":["2026-12-01"],"validation_b":["2026-12-15"]}
    def lookup(sym,c):
        assert sym=="ROSN"
        return ("folder",{"folds":[a]},None)
    monkeypatch.setattr(fore,"published",lookup)
    assert fore.plan("ROSN",{"calendar":"GAZP"})[0]==[a]
    monkeypatch.setattr(fore,"published",lambda sym,c:None)
    with pytest.raises(FileNotFoundError,match="01_robust_trial_selection"):
        fore.plan("ROSN",{})
    with pytest.raises(ValueError):
        fore.validate_splits([a],"2026-12-10")


def test_future_selection_rejected(monkeypatch,tmp_path):
    monkeypatch.setattr(rank,"WF",tmp_path)
    root=clock.scope(tmp_path)/"ROSN/01_walkforward/abc"
    root.mkdir(parents=True)
    (root/"folds.csv").touch()
    (root/"selection.json").write_text(json.dumps(dict(ticker="ROSN",
        session_contract=clock.contract(),development_only=True,best_active={"trial":1},
        development_last_day="2026-12-22")))
    with pytest.raises(ValueError,match="2026-12-22"):
        rank.published("ROSN",dict(wf_runs={},development_end="2026-12-20"))


def test_timed_from_fill_and_forced_exit(monkeypatch):
    monkeypatch.setenv("JERICHON_EXIT_MODE","penultimate")
    ticker,tape,folds=vol.synthetic()
    day=min(tape)
    f=folds[0][1].iloc[:7].copy()
    f["p_up"]=.8
    f["p_down"]=0.
    f["vol_ready"]=True
    f["instrument"]=ticker
    f["available_ts_ns"]=f.decision_ts_ns
    cfg=dict(capital=1000000,lot=10,mode="none",available_days=[day])
    ctx=replay.prepare(f,tape,[day],dict(mode="timed",params={"threshold":1},H_seconds=10))
    _,episodes,fills,*_=replay.run(ctx,cfg,6,detail=True)
    assert episodes[0]["duration_s"]==15
    assert fills[-1]["q_after"]==0 and fills[-1]["reason"]=="cutoff"
