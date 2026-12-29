"""Тикер, календарь и связь этапов. Все фикстуры локальные."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.tradeflow import research_setup as setup, session_clock as clock, mark7_data as data
from src.agents.tradeflow import mark8, mark8_rank as rank
from src.agents.volatility import mark3_run as vol

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ("tradeflow/mark_7", "tradeflow/mark_8", "volatility/mark_3")


@pytest.mark.parametrize("sub", SCOPE)
def test_literal_first_cell(sub):
    books = list((ROOT / "research" / sub).glob("0[123]_*.ipynb"))
    assert len(books) == (2 if sub.endswith("mark_3") else 3)
    for path in books:
        doc=json.loads(path.read_text(encoding="utf-8"))
        cells=["".join(c["source"]) for c in doc["cells"] if c["cell_type"]=="code"]
        env={}
        exec(cells[0],env)
        assert env["TICKER"] and env["EXIT_MODE"] in clock.MODES
        assert "setup.begin(TICKER, EXIT_MODE)" in cells[1]
        for code in cells:
            compile(code,str(path),"exec")
            assert all(key not in code for key in ("config.json","setup.settings(","setup.symbol("))


def test_switch_in_same_kernel(monkeypatch):
    monkeypatch.setenv("JERICHON_SYMBOL","ROSN")
    monkeypatch.setenv("JERICHON_EXIT_MODE","at21")
    assert setup.begin(" gazp ","penultimate")=="GAZP"
    assert clock.mode()=="penultimate"
    assert setup.begin("magn","at21")=="MAGN"
    assert clock.mode()=="at21"
    with pytest.raises(ValueError):
        setup.begin("../ROSN","at21")
    with pytest.raises(ValueError):
        setup.begin("ROSN","unknown")


def test_not_my_tape(tmp_path):
    p=tmp_path/"data/realtime/GAZP/day/trades.parquet"
    p.parent.mkdir(parents=True)
    pd.DataFrame({"SECID":["ROSN"]}).to_parquet(p)
    with pytest.raises(ValueError,match="ROSN"):
        data.load_raw(tmp_path,"GAZP")


def test_foreign_pointer(tmp_path,monkeypatch):
    monkeypatch.setattr(rank,"WF",tmp_path)
    d=clock.scope(tmp_path)/"GAZP/01_walkforward"
    rank.save(d/"current.json",dict(ticker="ROSN",run_id="abc",session_contract=clock.contract()))
    with pytest.raises(ValueError,match="current"):
        rank.source("GAZP",dict(wf_runs={}))
    assert rank.source("MAGN",dict(wf_runs={})) is None
    with pytest.raises(FileNotFoundError,match="notfound"):
        rank.published("MAGN",dict(wf_runs={"MAGN":"notfound"}))


def test_ticker_and_exit_before_recency(tmp_path,monkeypatch):
    monkeypatch.setattr(mark8,"HOME",tmp_path)
    monkeypatch.setenv("JERICHON_EXIT_MODE","penultimate")
    for rid,ticker,mode,status in [
        ("full_1","GAZP","penultimate","ready"),
        ("full_2","GAZP","at21","ready"),
        ("full_3","ROSN","penultimate","ready"),
        ("full_4","GAZP","penultimate","no_raw"),
    ]:
        folder=tmp_path/"outputs"/rid
        os.environ["JERICHON_EXIT_MODE"]=mode
        rank.save(folder/"selection.json",{ticker:status})
        rank.save(folder/"run.json",dict(run_id=rid,tickers=[ticker],session_contract=clock.contract(),development_end="2026-12-20"))
        rank.save(folder/ticker/"fit/split.json",dict(session_contract=clock.contract(),instrument=ticker))
        rank.save(folder/ticker/"fit/plan.json",dict(chosen=[1]))
    assert mark8.parent_run("GAZP")[0].name=="full_1"
    assert mark8.parent_run("ROSN")[0].name=="full_3"
    with pytest.raises(FileNotFoundError):
        mark8.parent_run("GAZP","full_3")
    with pytest.raises(FileNotFoundError):
        mark8.parent_run("GAZP","full_2")
    with pytest.raises(FileNotFoundError):
        mark8.parent_run("MAGN")
    os.environ["JERICHON_EXIT_MODE"]="at21"
    assert mark8.parent_run("GAZP")[0].name=="full_2"


def test_vol_never_mixes_forecasts(tmp_path,monkeypatch):
    monkeypatch.setattr(vol,"DIR",tmp_path)
    folder=tmp_path/"results/full_x"
    rank.save(folder/"forecast_complete.json",dict(ticker="MAGN"))
    rank.save(folder/"training.json",dict(ticker="MAGN",session_contract=clock.contract(),tf_run_id="full_1"))
    def gate(ticker,rid=None,tf_id=None):
        return vol.notebook("gate",ticker=ticker,mode="full",options={"fallback":"deny"},rid=rid,tf_id=tf_id)
    with pytest.raises(ValueError,match="тикер"):
        gate("GAZP","full_x")
    with pytest.raises(ValueError,match="запуск"):
        gate("MAGN","full_x","full_2")
    with pytest.raises(FileNotFoundError,match="ROSN"):
        gate("ROSN")


def test_no_autoselection_when_lot_unknown(tmp_path,monkeypatch):
    monkeypatch.setattr(mark8,"ROOT",tmp_path)
    with pytest.raises(ValueError,match="лот"):
        mark8.select_notebook("NEW","full",{"lot_sizes":{}},missing_search={"search":{}})


def test_cli_uses_notebook_in_memory(tmp_path):
    from src.tradeflow.recalculate import cells
    p=tmp_path/"local.ipynb"
    p.write_text(json.dumps({"cells":[{"cell_type":"code","source":['TICKER="GAZP"\n','EXIT_MODE="penultimate"\n'] }]}))
    original=p.read_bytes()
    ns=cells(p,"ROSN","at21")
    assert (ns["TICKER"],ns["EXIT_MODE"])==("ROSN","at21")
    assert p.read_bytes()==original

