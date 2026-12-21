import json
import math
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from src.agents.risk_manager import (
    Allocator,
    Event,
    History,
    Instrument,
    Limits,
    estimate,
    log_growth,
)
from src.agents.risk_manager.inputs import prepare, synthetic, fixed_units
from src.agents.risk_manager.run import DEFAULT_CONFIG, run
from src.agents.risk_manager.study import paths, past_risk

CFG = json.loads(DEFAULT_CONFIG.read_text(encoding="utf8"))


def manager(tickers="A", mode="first", capital=10000, lot=1, **kw):
    spec = {s: Instrument(lot, s, True) for s in tickers}
    c = Limits(
        **(
            dict(
                instrument_share=1,
                sector_share=1,
                headroom=0,
                short_collateral=1,
                long_apr=0,
                short_apr=0,
                roundtrip_bps=0,
                reserve_bps=0,
            )
            | kw
        )
    )
    return Allocator(capital, spec, c, mode)


def ev(t=1, s="A", act="OPEN_LONG", p=100, **kw):
    return Event(
        f"{s}-{t}", s, t, t, "2026-01-01", p, act, **(dict(allow_new_risk=True) | kw)
    )


def test_sparse_and_no_loss():
    assert estimate([0.1, -0.2]).f is None
    assert estimate([0.1] * 35).reason == "no_loss"
    assert estimate([]).f is None


def test_optimum_and_ruin():
    assert estimate([-0.1] * 40).f == 0
    a = estimate([0.01, 0.01, 0.01, -0.01] * 10, scenario_loss=0.05)
    assert a.f == pytest.approx(0.5)
    assert a.weight == pytest.approx(10)
    assert log_growth([-0.25], 4) == -math.inf
    with pytest.raises(ValueError):
        estimate([np.nan])


def test_history_shrink_unknown_and_vol():
    h = History(CFG["sizing"])
    for i in range(80):
        h.add("LOW", 1, 0.01 if i % 4 else -0.01)
    for i in range(32):
        h.add("HIGH", 1, -0.01)
    e = ev(regime_id="HIGH")
    x, stats = h.size(e, 1, "R3", 0.1, 1)
    assert 0 < stats["shrink_weight"] < 1 and x < h.size(ev(), 1, "R3", 0.1, 1)[0]
    assert h.size(ev(), 1, "R3", 0.25, 1) == h.size(ev(), 1, "R2", 0.25, 1)
    assert h.size(ev(H_seconds=1200, sigma_clock_bps=100), 1, "R4", 1, 1)[0] == 0.5


@pytest.mark.parametrize("cap", [0, -1, 3.50001, 4, float("nan"), float("inf")])
def test_hard_limit(cap):
    with pytest.raises(ValueError):
        Limits(gross_cap=cap)


def test_round_and_fee():
    a = manager(lot=10, roundtrip_bps=6)
    a.replay([ev()])
    assert a.book.qty["A"] == 9
    assert a.book.fees == pytest.approx(2.7)
    a.replay([ev(2, act="CLOSE")])
    assert a.book.episodes[0]["r"] == pytest.approx(-0.0006)


def test_joint_and_tie():
    for order in ("AB", "BA"):
        a = manager("AB", "joint")
        a.replay([ev(s=s) for s in order])
        assert a.book.qty == {"A": 50, "B": 50}
        a = manager("AB")
        a.replay([ev(s=s) for s in order])
        assert a.book.qty == {"A": 100, "B": 0}


def test_partial_fill_pending_cancel():
    a = manager("AB")
    a.begin([ev()])
    o = a.entries()[0]
    b = a.book
    b.confirm(o, 100, 30)
    assert b.snapshot()["reserved_gross"] == 7000
    a.replay([ev(2, "B")])
    assert not b.qty["B"]
    b.cancel(o)
    a.replay([ev(3, "B")])
    assert b.qty["B"] == 70
    with pytest.raises(ValueError):
        b.confirm(o, 100)


def test_pending_exit_no_capacity():
    a = manager("AB")
    a.replay([ev()])
    exit = a.begin([ev(2, act="CLOSE"), ev(2, "B")])[0]
    assert not a.entries()
    a.book.confirm(exit, 100)
    assert a.book.gross == 0


def test_reverse_exit_must_fill():
    a = manager()
    a.replay([ev()])
    x = a.begin([ev(2, act="REVERSE", desired_side=-1)])
    assert len(x) == 1 and not a.entries()
    a.book.confirm(x[0], 100)
    assert not a.book.qty["A"]
    a.replay([ev(3)])
    a.replay([ev(4, act="REVERSE", desired_side=-1)])
    assert [f["after"] for f in a.book.fills[-2:]] == [0, -100]
    a.replay([ev(5, act="REVERSE", desired_side=1, allow_new_risk=False)])
    assert not a.book.gross


def test_no_short_cash_reuse():
    a = manager("AB", short_collateral=1.25)
    a.replay([ev(act="OPEN_SHORT")])
    assert a.book.cash == 18000 and a.book.equity == 10000
    a.replay([ev(2, "B")])
    assert a.book.qty["B"] == 0
    a.book.spec["B"] = Instrument(1, "B", False)
    a.replay([ev(3, "B", "OPEN_SHORT")])
    assert a.rejected[-1]["reason"] == "no_borrow"


def test_duplicate_hold_and_unchanged_quantity():
    a = manager()
    a.replay([ev()])
    with pytest.raises(ValueError):
        a.replay([ev()])
    a.replay([ev(2, act="HOLD", p=130)])
    a.replay([ev(3, p=130)])
    assert len(a.book.fills) == 1 and a.book.qty["A"] == 100


def test_gap_forced_no_price_and_later_exit():
    a = manager("AB", "joint", gross_cap=3.5, daily_loss=0.5, max_drawdown=0.8)
    a.replay([ev(), ev(s="B")])
    assert a.book.gross == 35000
    a.replay([ev(2, act="HOLD", p=99), ev(2, "B", "HOLD", None)])
    assert a.pre_gross > 3.5 * a.pre_equity and a.book.liquidate == {"B"}
    a.replay([ev(3), ev(3, "B", "HOLD", 100, allow_new_risk=False)])
    assert not a.book.gross and not a.book.liquidate


def test_daily_trigger_precedes_veto():
    a = manager()
    a.replay([ev()])
    a.replay([ev(2, act="REVERSE", desired_side=-1, p=95, allow_new_risk=False)])
    assert a.book.kill == "daily_loss" and a.book.gross == 0
    a.replay([ev(3)])
    assert not a.book.gross
    a.replay([replace(ev(4), session_date="2026-01-02")])
    assert a.book.gross


def test_participation_and_increase():
    a = manager(participation=0.1)
    a.replay([ev(volume_lots=215)])
    a.replay([ev(2, act="INCREASE", volume_lots=200)])
    assert a.book.qty["A"] == 41
    a.replay([ev(3, act="REDUCE", reduce_lots=15)])
    assert a.book.qty["A"] == 26
    a.replay([ev(4, act="CLOSE")])
    assert len(a.book.episodes) == 1 and a.book.episodes[0]["committed"] == 4100


def test_borrow_and_accounting():
    a = manager(gross_cap=2, long_apr=0.365)
    a.replay([ev()])
    a.replay([ev(1 + 86400 * 10**9, act="CLOSE")])
    assert a.book.funding == pytest.approx(10)
    assert a.book.episodes[0]["net_pnl"] == pytest.approx(-10)
    assert a.book.equity == pytest.approx(9990)


def test_cancel_stale():
    a = manager()
    a.begin([ev()])
    o = a.entries()[0]
    a.book.advance(6 * 10**9, o.event.session_date, {"A": 100})
    with pytest.raises(ValueError):
        a.book.confirm(o, 100)
    a.book.cancel(o)
    a.replay([replace(ev(7 * 10**9), available_ts_ns=14 * 10**9)])
    assert a.rejected[-1]["reason"] == "late"


def test_fixed_unit_and_same_timestamp():
    batches = [
        [ev()],
        [ev(2, act="INCREASE")],
        [ev(3, act="REVERSE", p=110, desired_side=-1)],
        [ev(4, act="CLOSE", p=105)],
    ]
    units = fixed_units(batches, 6)
    assert len(units) == 2 and units[0]["r"] == pytest.approx(0.1 - 2.1 * 0.0003)
    assert units[1]["r"] == pytest.approx((5 - 215 * 0.0003) / 110)


def test_causal_prefix_and_reconciliation():
    d, cal, _ = synthetic(CFG)
    batches, coverage = prepare(d, cal, CFG)
    units = fixed_units(batches, 6)

    def sim(u):
        return paths(batches, coverage, u, CFG, 200000, 6, 1, "R3_25", "joint")

    a, x, days = sim(units)
    future = batches[78][0].ts
    _, y, _ = sim([r if r["exit_ts_ns"] < future else r | dict(r=10) for r in units])
    pd.testing.assert_frame_equal(x.iloc[:79], y.iloc[:79])
    assert a.book.equity == pytest.approx(
        a.book.initial + sum(r["net_pnl"] for r in a.book.episodes)
    )
    assert (days["return"] + 1).prod() == pytest.approx(a.book.equity / a.book.initial)
    assert days.no_trade.sum() >= 1
    cov = past_risk(batches, CFG)
    assert len(cov) and (cov["asof"] < cov.session_date).all()


def test_reject_bad_schema():
    d, cal, _ = synthetic(CFG)
    for bad in [
        d.drop(columns="action"),
        pd.concat([d, d.iloc[:1]]),
        d.assign(allow_new_risk="unknown"),
        d.assign(decision_ts_ns=1.2),
    ]:
        with pytest.raises(ValueError):
            prepare(bad, cal, CFG)


def test_integrated_cli(tmp_path):
    d, cal, _ = synthetic(CFG)
    d.iloc[:120].to_parquet(tmp_path / "e.parquet")
    cal.iloc[:2].to_csv(tmp_path / "c.csv", index=False)
    p = run(
        mode="integrated",
        events=tmp_path / "e.parquet",
        calendar=tmp_path / "c.csv",
        output=tmp_path,
    )
    assert json.loads((p / "manifest.json").read_text())["state"] == "complete"
    assert (p / "equity.png").is_file()
    assert json.loads((p / "frozen_allocator.json").read_text())["variant"] == "R0"


def test_headroom_is_portfolio_wide():
    a = manager(
        "AB",
        headroom=0.1,
        instrument_share=0.7,
        gross_cap=3.5,
        roundtrip_bps=12,
        reserve_bps=8,
    )
    a.replay([ev(), ev(s="B")])
    assert 3.0 < a.book.gross / a.book.equity <= 3.15


def test_missing_price_is_unresolved():
    a = manager()
    a.replay([ev()])
    a.replay([ev(2, act="CLOSE", p=None)])
    assert a.book.qty["A"] and a.book.liquidate
    a.replay([ev(3, act="HOLD", allow_new_risk=False)])
    assert not a.book.qty["A"]


def test_frozen_clock_and_history():
    from src.agents.risk_manager.frozen import FrozenPaper

    m = dict(
        settings=CFG,
        asof_ns=1,
        style="R2_25",
        capital=100000,
        allocation="static",
        gross_cap=1,
        cost_bps=6,
        history_count=1,
    )
    with pytest.raises(ValueError):
        FrozenPaper(m)
    row = dict(
        entry_id="origin", regime_id="UNKNOWN", side=1, r=0.01, cost_bps=6, exit_ts_ns=1
    )
    a = FrozenPaper(m, [row])
    with pytest.raises(ValueError):
        a.begin([ev(1, "GAZP")])
    assert not a.begin([ev(2, "GAZP")])
    assert a.entries()[0].target_lots > 0


def test_joint_sector_limit():
    a = manager("AB", "joint", sector_share=0.4)
    a.book.spec["B"] = Instrument(1, "A", True)
    a.replay([ev(), ev(s="B")])
    assert a.book.qty == {"A": 20, "B": 20}
