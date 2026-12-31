"""Local deterministic regression suite. No account or API keys."""

import pickle, random, socket
import pandas as pd
import pytest
import numpy as np
from src.agents.volatility.mark4_engine import Engine, MS, NS, cutoff_ns
from src.agents.volatility.mark4_audit import same, verify, tf
from src.agents.volatility.mark3_forecast import features

D = "2026-01-05"
T = cutoff_ns(D, "10:00")
S = "GAZP"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*a, **kw):
        raise AssertionError("network")

    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket.socket, "connect_ex", fail)
    monkeypatch.setattr(socket, "create_connection", fail)


def book(lots=None, **change):
    lots = lots or {S: 10}
    e = Engine(
        lots,
        dict(
            capital=100000,
            gross=1.0,
            budget=1.0,
            integer=True,
            short=True,
            cost=0,
            send_ms=0,
            cancel_ms=100,
            calc_ms=0,
            gate_ms=0,
            gate_wait_ms=0,
            vol_ttl_ms=5000,
            ttl_ms=5000,
            wait_ms=5000,
            spread=0,
            slip=0,
            participation=0,
            reject_every=0,
            variant="vol_state",
            stop="20:55",
            close="21:00",
            versions={s: "v" for s in lots},
        )
        | change,
    )
    e.start(D, {s: dict(h=60, mode="state") for s in lots})
    return e


def trade(e, n, p=100, size=100, s=S):
    t = T + n * MS
    return e.push(s, t, t, n, p, size, 1)


def aim(e, w, s=S):
    e.target(s, dict(event_id=str(e.now), decision_ts_ns=e.now), w)


def sig(**change):
    return (
        dict(
            instrument=S,
            event_id="old",
            seq=0,
            H_seconds=60,
            vol_ok=True,
            allow_long=True,
            allow_short=True,
            model_sha256="v",
            session_date=D,
            decision_ts_ns=T,
            available_ts_ns=T,
            p_down=0.1,
            p_up=0.8,
            p_flat=0.1,
            mu_bps=10,
            signal_scale=0.1,
            ready=True,
        )
        | change
    )


def test_sizing():
    e = book()
    trade(e, 0)
    for n, (w, q) in enumerate(zip([0.6, 0.8, 0.5, 0.5, -0.3, 0], [60, 80, 50, 50, -30, 0])):
        aim(e, w)
        trade(e, n * 2 + 1)
        trade(e, n * 2 + 2)
        assert e.q[S] == q
    assert [a["delta_lots"] for a in e.fills] == [60, 20, -30, -50, -30, 30]
    assert e.nav() == 100000


@pytest.mark.parametrize("rate", [0, 6, 8, 12])
def test_short_fee(rate):
    e = book({S: 1}, capital=100, cost=rate)
    trade(e, 0)
    aim(e, -1)
    trade(e, 1)
    aim(e, 0)
    trade(e, 2, 101)
    assert e.nav() == pytest.approx(99 - 201 * rate / 20000)
    assert e.episodes[0]["net"] == pytest.approx(-1 - 201 * rate / 20000)


def test_restart():
    e = book(participation=1.0)
    trade(e, 0)
    aim(e, 0.6)
    e = Engine.restore(pickle.dumps(e), e.snapshot())
    assert e.known
    trade(e, 1)
    aim(e, 0.8)
    trade(e, 2, size=7)
    aim(e, 0.8)
    assert len(e.orders) == 2 and e.pending[S]["remaining"] == 13
    aim(e, 0.5)
    trade(e, 3, size=2)
    assert e.q[S] == 69
    trade(e, 104)
    assert e.q[S] == 50 and e.orders[1]["status"] == "cancelled"
    e = Engine.restore(pickle.dumps(e), {})
    assert not e.known
    aim(e, 0.8)
    assert not e.pending
    aim(e, 0)
    trade(e, 105)
    assert e.q[S] == 0


def test_clock_gap_and_cutoff():
    e = book(short=False)
    trade(e, 0)
    aim(e, 0.6)
    trade(e, 1)
    aim(e, -0.5)
    trade(e, 2)
    assert e.q[S] == 0 and not e.pending
    aim(e, 0.4)
    trade(e, 3)
    close = cutoff_ns(D, "21:00")
    e.tick(close)
    assert e.pending[S]["remaining"] == -40
    aim(e, 1)
    e.push(S, close, close, 123, 101, 100, 1)
    assert e.q[S] == 40
    e.push(S, close + 1, close + 1, 124, 101, 100, 1)
    assert e.q[S] == 0 and not e.pending
    e = book()
    trade(e, 0)
    aim(e, 0.3)
    trade(e, 1)
    e.finish()
    assert e.daily[-1]["residual"] == 30000 and e.pending[S]["reduce"]
    e.start("2026-01-06", {S: dict(h=60, mode="state")})
    t = cutoff_ns("2026-01-06", "07:00")
    e.push(S, t, t, 1, 99, 10, 1)
    assert e.q[S] == 0 and e.nav() == 99700
    e = book()
    e.finish()
    assert e.decisions[-1]["result"] == "no_price"


def test_portfolio():
    e = book({S: 10, "MAGN": 10})
    trade(e, 0)
    trade(e, 0, s="MAGN")
    aim(e, 0.7)
    aim(e, 0.7, "MAGN")
    assert e.pending["MAGN"]["remaining"] == 30
    trade(e, 1)
    trade(e, 1, s="MAGN")
    assert e.cash == 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(instrument="ROSN"),
        dict(instrument="MAGN"),
        dict(H_seconds=5),
        dict(model_sha256="bad"),
        dict(session_date="2026-01-06"),
    ],
)
def test_identity(bad):
    e = book()
    with pytest.raises(ValueError):
        e.push(S, T, T, 1, 100, 1, 1, [sig(**bad)], True)


def test_feed():
    e = book()
    e.push(S, T, T, 1, 100, 1, 1, [sig()])
    e.push(S, T, T, 2, 101, 1, 1, [sig()])
    assert not e.orders
    trade(e, 10)
    assert not e.fills
    trade(e, 11)
    assert len(e.fills) == 1 and e.orders[0]["submitted_ns"] == T + 10 * MS
    assert trade(e, 11) == "duplicate"
    assert e.push(S, T, T + 12 * MS, 3, 101, 1, 1) == "late"
    with pytest.raises(ValueError):
        e.push(S, T, T + 13 * MS, 1, 107, 1, 1)
    with pytest.raises(ValueError):
        e.push(S, T, T + 14 * MS, None, 100, 1, 1)


@pytest.mark.parametrize(
    "opts",
    [
        dict(gate_ms=1000),
        dict(vol_ttl_ms=1),
        dict(variant="wait_full"),
        dict(ttl_ms=1),
        dict(reject_every=1),
    ],
)
def test_veto(opts):
    e = book(**opts)
    e.push(S, T, T, 1, 100, 1, 1, [sig(ready=False)])
    trade(e, 10)
    trade(e, 11)
    assert not e.fills


def test_missing_gate_blocks_opening_only():
    e = book()
    trade(e, 0)
    aim(e, 0.5)
    trade(e, 1)
    t = T + 2 * MS
    e.push(S, t, t, 2, 100, 100, 1, [sig(decision_ts_ns=t, p_up=0.1, p_down=0.8, vol_ok=False)], True)
    trade(e, 3)
    assert e.q[S] == 0 and S not in e.pending
    assert e.decisions[-1]["denied"]


def test_perturb(tmp_path):
    f = tmp_path / "weights"
    f.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(f, "0" * 64)
    x = pd.DataFrame([dict(event_id="x", p_up=0.51, threshold=0.5)])
    for k in ["p_up", "threshold"]:
        with pytest.raises(ValueError):
            same(x, x.assign(**{k: 0.6}), x.columns, dict(atol=1e-7, rtol=1e-6), "forecast")


def test_prefix_and_chunks():
    raw = tf.smoke_raw(13)
    ds = list(raw)[:3]
    day = ds[-1]
    t, p, q, s = raw[day]
    part = {k: raw[k] for k in ds}
    full = tf.data.build_base(part, "SYN")
    part[day] = tuple(a[:500] for a in raw[day])
    early = tf.data.build_base(part, "SYN")
    cols = ["regime", "smooth60", "tfi_25", "price"] + tf.data.CLUSTER_COLS
    pd.testing.assert_frame_equal(early[cols], full.iloc[: len(early)][cols])
    d = t[30:490:5]
    pd.testing.assert_frame_equal(features(t, p, d, [60]), features(t[:500], p[:500], d, [60]))

    def simulate(n, seed):
        e = book()
        rng = random.Random(seed)
        j = 0
        while j < n:
            for i in range(j, min(n, j + rng.randint(1, 11))):
                a = T + i * MS
                e.push(
                    S,
                    a,
                    a,
                    i,
                    100 + i * 0.01,
                    10,
                    1,
                    [sig(decision_ts_ns=a, available_ts_ns=a, event_id=str(i))] if i % 10 == 0 else [],
                )
                j += 1
            e = Engine.restore(pickle.dumps(e), e.snapshot())
        return e

    a, b = simulate(51, 1), simulate(90, 2)
    assert a.fills == b.fills[: len(a.fills)] and a.decisions == b.decisions[: len(a.decisions)]
    assert a.fills
    assert a.push(S, T + 50 * MS, T + 50 * MS, 50, 100.5, 10, 1) == "duplicate"
    c = simulate(90, 44)
    assert (
        b.fills == c.fills
        and b.orders == c.orders
        and b.daily == c.daily
        and b.snapshot() == c.snapshot()
    )


def test_timed_horizon_from_fill():
    e = book()
    e.start("2026-01-06", {S: dict(h=60, mode="timed")})
    t = cutoff_ns("2026-01-06", "10:00")
    e.push(S, t, t, 1, 100, 100, 1)
    aim(e, 0.5)
    e.push(S, t + NS, t + NS, 2, 100, 100, 1)
    e.tick(t + 60 * NS)
    assert not e.pending
    e.tick(t + 61 * NS)
    assert e.pending[S]["remaining"] == -50
    assert e.q[S] == 50


def test_measured_delay_and_partial():
    e = book(participation=0.5)
    e.push(S, T, T, 10, 100, 1, 1, [sig(calc_ms=500, send_ms=100)], True)
    trade(e, 500)
    trade(e, 600)
    assert not e.fills
    trade(e, 601, size=14)
    assert e.q[S] == 7 and e.fills[-1]["remaining"] == 93
    assert e.latency["compute"] == [500]


def test_counterfeit_signal_changes_threshold():
    from src.agents.tradeflow.mark8_policy import Policy, Event

    a = Event("f", T, T, 0.1, 0.1, 0.8, 10, 0.7)
    x = Policy(entry=0.99999999).decide(a, 0, 0)
    y = Policy(entry=1.00000001).decide(a, 0, 0)
    assert x.action != y.action
    with pytest.raises(ValueError) as err:
        same(
            pd.DataFrame([vars(x)]),
            pd.DataFrame([vars(y)]),
            ["action"],
            dict(atol=1e-7, rtol=1e-6),
            "actions",
        )
    assert err.value.args[0]["row"] == 0


def test_multiple_snapshots_one_ns():
    e = book()
    e.push(S, T, T, 4, 100, 100, 1, [sig(), sig(event_id="second", seq=1)], True)
    trade(e, 1)
    assert len(e.processed) == 2 and len(e.orders) == 1 and len(e.fills) == 1


def test_portfolio_runner(tmp_path):
    from src.agents.volatility.mark4 import simulate
    from src.agents.volatility.mark4_report import Report

    e = book({S: 10, "MAGN": 10})
    opt = e.c | dict(
        runs={s: ("", "") for s in e.lots},
        lots=e.lots,
        costs=[6],
        risks=["H1"],
        variants=["vol_state"],
        stress=False,
        exit_mode="penultimate",
    )
    blocks = []
    close = cutoff_ns(D, "21:00")
    for s in e.lots:
        ts = [T, T + MS, T + 2 * MS, close + MS]
        z = pd.DataFrame(
            dict(received_ns=ts, t=ts, tradeno=range(4), price=100.0, quantity=100, s=1, complete=True)
        )
        blocks.append(
            dict(
                s=s,
                days=[D],
                fold=0,
                c=dict(run_id="tf_" + s),
                rid="v_" + s,
                m=dict(model_sha256="v"),
                vm=dict(model_sha256="vv"),
                policies={"vol_state": dict(mode="state", h=60)},
                feed={D: (z, {T: [sig(instrument=s, event_id=s + "-a")]})},
            )
        )
    out = Report(tmp_path / "audit")
    simulate(blocks, opt, out, True)
    out.finish(None, "history", opt)
    d = pd.read_csv(out.path / "equity.csv")
    assert d.residual.iloc[0] == 0 and 99900 < d.equity.iloc[0] < 100000
    f = pd.read_parquet(out.path / "fills.parquet")
    assert f.q_after.abs().max() <= 100 and abs(f.fee.sum() + d.net.iloc[0]) < 0.001
