"""Проверки без доступа к сети, ключам или клиентам биржи."""

from dataclasses import replace
import random
import socket
import pytest
import pandas as pd
from src.agents.risk_manager.contracts import Instrument, Limits
from src.agents.risk_manager.mark2_portfolio import PaperRisk
from src.agents.risk_manager.mark2_target import (
    Signal,
    Rule,
    delta_lots,
    propose,
    optimal_lots,
)
from src.agents.risk_manager.mark2_sources import purged


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kw):
        raise AssertionError("network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


def engine(rule=Rule(), short=True, filtered=False, multi=False, **kw):
    specs = {"X": Instrument(10, "A", short)}
    if multi:
        specs["Y"] = Instrument(10, "A", short)
    limits = Limits(
        **(
            dict(
                instrument_share=1,
                sector_share=1,
                headroom=0,
                reserve_bps=0,
                roundtrip_bps=0,
                short_collateral=1,
                short_apr=0,
                long_apr=0,
            )
            | kw
        )
    )
    a = PaperRisk(
        100000, specs, limits, dict.fromkeys(specs, 1 / len(specs)), rule, filtered
    )
    a.advance(10, "2026-01-01", dict.fromkeys(specs, 100.0))
    return a


def message(a, u, action=None, ticker="X", eid=None, **kw):
    now = a.book.now
    return Signal(
        eid or f"{ticker}-{now}",
        ticker,
        now,
        now,
        now + 1000,
        10,
        action or ("CLOSE" if not u else "OPEN_LONG" if u > 0 else "OPEN_SHORT"),
        u,
        **kw,
    )


def next_tick(a, price=100.0):
    b = a.book
    a.advance(b.now + 1, b.day, dict.fromkeys(b.spec, price))


def execute(a, k="X", lots=None, price=100.0):
    o = a.book.pending[k]
    next_tick(a, price)
    return a.fill(
        k, o.order_id, f"exec-{k}-{a.book.now}", lots or abs(a.working(k)), price
    )


def opened(a, u=0.6, **kw):
    a.batch([message(a, u, **kw)])
    execute(a)
    return a


def test_table():
    a = engine()
    for u, action, delta, q in [
        (0.6, "OPEN_LONG", 60, 60),
        (0.8, "INCREASE", 20, 80),
        (0.5, "REDUCE", -30, 50),
        (0.5, "INCREASE", 0, 50),
        (-0.3, "REVERSE", -50, -30),
        (0, "CLOSE", 30, 0),
    ]:
        d = a.batch([message(a, u, action)])[0]
        assert a.working("X") == d.delta_lots == delta
        if delta:
            execute(a)
        if action == "REVERSE":
            assert a.book.qty["X"] == 0 and a.working("X") == -30
            execute(a)
        assert a.book.qty["X"] == q
        next_tick(a)
    assert a.finish()["equity"] == 100000
    assert [x["delta_lots"] for x in a.book.fills] == [60, 20, -30, -50, -30, 30]


def test_partial_remaining_resubmission_duplicate():
    a = opened(engine())
    s = message(a, 0.8, "INCREASE")
    a.batch([s])
    execute(a, lots=7)
    assert a.book.qty["X"] == 67 and a.working("X") == 13
    assert not a.batch([s])
    assert not a.batch([message(a, 0.8, "INCREASE")])[0].delta_lots
    o = a.book.pending["X"]
    a.request_cancel("X")
    next_tick(a)
    d = a.cancelled("X", o.order_id)
    assert d.order_id != o.order_id and a.working("X") == 13
    execute(a)
    assert a.book.qty["X"] == 80


def test_late_partial_conflict():
    a = opened(engine())
    a.batch([message(a, 0.8, "INCREASE")])
    o = a.book.pending["X"]
    next_tick(a)
    d = a.batch([message(a, -0.3, "REVERSE")])[0]
    assert d.reason == "wait_cancel" and not d.order_id
    execute(a, lots=2)
    assert a.working("X") == 18
    a.cancelled("X", o.order_id)
    assert a.working("X") == -62
    execute(a)
    assert a.working("X") == -30
    execute(a)
    assert a.book.qty["X"] == -30


def test_late_full_before_cancel_ack():
    a = engine()
    d = a.batch([message(a, 0.5)])[0]
    next_tick(a)
    a.batch([message(a, 0)])
    execute(a)
    a.cancelled("X", d.order_id)
    assert a.working("X") == -50
    execute(a)
    a.finish()


def test_restart():
    a = engine()
    s = message(a, 0.5)
    d = a.batch([s])[0]
    b = PaperRisk.restore(a.checkpoint())
    with pytest.raises(ValueError):
        b.reconcile(0, {}, {}, [])
    b.reconcile(100000, {"X": 0}, {d.order_id: 50}, [])
    assert not b.batch([s])
    execute(b)
    f = b.book.fills[-1]
    b = PaperRisk.restore(b.checkpoint())
    b.reconcile(b.book.cash, {"X": 50}, {}, [f["execution_id"]])
    b.fill("X", d.order_id, f["execution_id"], 50, 100.0)
    assert len(b.book.fills) == 1
    with pytest.raises(ValueError):
        b.batch([replace(s, u=0.4)])


def test_two_tickers_reserve_no_recycling():
    a = engine(multi=True, sector_share=0.7)
    result = a.batch([message(a, 1, ticker="Y"), message(a, 1)])
    assert [d.equity for d in result] == [100000, 100000]
    assert [d.budget for d in result] == [50000, 50000]
    assert a.working("X") == 50 and a.working("Y") == 20
    execute(a)
    execute(a, "Y")
    a.batch([message(a, 0), message(a, 1, ticker="Y")])
    assert a.working("Y") == 0 and a.working("X") == -50
    execute(a)
    a.batch([message(a, 1, ticker="Y")])
    assert a.working("Y") == 30


def test_short_and_veto():
    a = engine(short=False)
    assert a.batch([message(a, -1)])[0].reason == "short_limit"
    a = engine(filtered=True)
    opened(
        a,
        vol_ready=True,
        allow_long=True,
        vol_available_ns=10,
        vol_until_ns=100,
        vol_horizon_s=10,
    )
    assert a.batch([message(a, 0.8, "INCREASE")])[0].reason == "vol_unavailable"
    next_tick(a)
    a.batch([message(a, 0.4, "REDUCE")])
    execute(a)
    a.batch(
        [
            message(
                a,
                -0.3,
                "REVERSE",
                vol_ready=True,
                vol_horizon_s=10,
                vol_available_ns=10,
                vol_until_ns=200,
            )
        ]
    )
    execute(a)
    assert not a.working("X")
    a.finish()


def test_forced_even_in_band_and_exit_pending():
    a = opened(engine(Rule(kind="H2", band=0.2)))
    a.filtered = True
    a.batch([message(a, 0.59, "REDUCE", forced=True)])
    assert a.working("X") == -1
    execute(a)
    a.cutoff()
    with pytest.raises(RuntimeError):
        a.finish()
    execute(a)
    a.finish()


def test_expiration_hold_no_rebalance_and_rounding():
    a = opened(engine())
    next_tick(a, 98.0)
    assert not a.batch([]) and not a.working("X")
    assert a.batch([message(a, None, "HOLD")])[0].target_lots == 60
    next_tick(a)
    a.batch([message(a, 0)])
    execute(a)
    a.batch([message(a, 0.00001)])
    assert not a.working("X")
    assert not a.batch([message(a, 0.00001)])
    a.finish()


def test_drawdown_pressure_margin_short():
    with pytest.raises(ValueError):
        engine(gross_cap=3.51)
    a = engine(short_collateral=1.1, instrument_share=0.8)
    a.batch([message(a, -1)])
    assert a.working("X") == -80
    execute(a)
    next_tick(a, 108)
    a.batch([message(a, None, "HOLD")])
    assert a.working("X") == 80
    execute(a, price=108)
    a.finish()


def test_short_minus_one_and_commission():
    for rt in (0, 6, 8, 12):
        a = PaperRisk(
            100000,
            {"X": Instrument(1, "A", True)},
            Limits(roundtrip_bps=rt, short_apr=0),
            {"X": 1.0},
        )
        a.advance(10, "2026-01-01", {"X": 100.0})
        opened(a, -0.001)
        a.cutoff()
        execute(a, price=101.0)
        assert a.finish()["equity"] == pytest.approx(99999 - 201 * rt / 20000)


@pytest.mark.parametrize("rule", [Rule(kind="H2"), Rule(kind="H3", step=1.0)])
def test_equal_h1(rule):
    a = engine()
    for q in (-67, -12, 0, 29, 60):
        for u in (-0.9, -0.6, 0, 0.4, 0.7):
            s = message(a, u)
            assert (
                propose(s, rule, q, 0.01, 1.0, 0.0, 10).desired
                == propose(s, Rule(), q, 0.01, 1.0, 0.0, 10).desired
            )


def test_steps():
    a = opened(engine())
    a.rule = Rule(kind="H3", step=0.5)
    for k in (70, 75):
        a.batch([message(a, 0.8, "INCREASE")])
        execute(a)
        assert a.book.qty["X"] == k
    assert delta_lots(80, 67, 13) == 0


def test_h4_exhaustive():
    rng = random.Random(44)
    for _ in range(2000):
        q = rng.randrange(-15, 16)
        lo, hi = -rng.randrange(16), rng.randrange(16)
        mu = rng.uniform(-0.01, 0.01)
        sig = rng.choice([0.0, rng.uniform(0.0001, 0.05)])
        cost = rng.choice([0.0, 0.0004, 0.002])
        gamma = rng.uniform(0.1, 500)
        u = rng.uniform(0.0001, 0.2)

        def obj(k):
            return (
                mu * k * u - 0.5 * gamma * sig**2 * (k * u) ** 2 - cost * abs(k - q) * u
            )

        want = max(range(lo, hi + 1), key=lambda k: (obj(k), -abs(k - q)))
        assert want == optimal_lots(q, u, lo, hi, mu, sig, gamma, cost)
    assert optimal_lots(3, 0.01, -5, 9, 0.0, 0.0, 1.0, 0.0) == 3


def test_h4_invalid_and_horizon():
    a = engine(Rule(kind="H4"))
    for j in (None, -1.0, float("nan")):
        next_tick(a)
        a.batch(
            [
                message(
                    a,
                    0.8,
                    mu_bps=50.0,
                    sigma_bps=j,
                    vol_ready=True,
                    vol_available_ns=10,
                    vol_until_ns=100,
                    vol_horizon_s=10,
                )
            ]
        )
        assert not a.working("X")
    assert list(purged([0, 5, 9, 10, 11], 10)) == [False, True, True, False, False]

def test_empty_tape_and_limits_identity():
    from src.agents.risk_manager.mark2_replay import sessions
    from types import SimpleNamespace
    with pytest.raises(ValueError):
        sessions(SimpleNamespace(a=["d"], tape={"d":([],[])}),"A",{})
    a=engine()
    for r in [Rule(kind="H2"),Rule(kind="H3",step=1.)]:
        assert propose(message(a,1),r,0,.01,1.,0.,10,max_weight=.39).desired==100
