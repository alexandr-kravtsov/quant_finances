import numpy as np
import pytest
from src.agents.volatility.mark3_gate import decide, target
from src.agents.volatility.mark3_forecast import features, labels, N, predict_snapshot
from src.agents.volatility.mark3_run import main, DIR, ROOT, synthetic, read
import pandas as pd, joblib

t = dict(
    event_id="a",
    instrument="X",
    decision_ts_ns=10,
    fold_id=1,
    H_seconds=595,
    ready=True,
    cost_model_id="rt6",
)
v = dict(t, available_ts_ns=10, sigma_clock_bps=1)
c = dict(mode="sigma", lo=2)


def gate(a, vol=v, cfg=c):
    return decide(t, vol, dict(action=a, desired_side=-1), cfg)


@pytest.mark.parametrize("k", ["H_seconds", "event_id", "decision_ts_ns", "fold_id"])
def test_mismatch(k):
    with pytest.raises(ValueError):
        gate("OPEN_SHORT", v | {k: 0})


def test_block():
    assert target(0, -3, gate("OPEN_SHORT")) == 0
    assert target(-1, -3, gate("INCREASE")) == -1
    assert target(3, 0, gate("CLOSE", None)) == 0
    assert target(3, 1, gate("REDUCE", None)) == 1


def test_reverse():
    assert target(3, -2, gate("REVERSE")) == 0
    assert target(3, -2, gate("REVERSE", v, c | dict(reverse="hold"))) == 3
    assert target(3, -2, gate("REVERSE", v, c | dict(lo=0))) == -2


def test_missing():
    assert gate("OPEN_LONG", None)["reason"] == "UNAVAILABLE"
    assert not gate("OPEN_LONG", v | dict(available_ts_ns=11))["allow_new_risk"]
    assert gate("OPEN_LONG", None, c | dict(fallback="baseline"))["allow_new_risk"]


def test_prefix():
    a = np.arange(501) * N
    p = 100 + np.sin(a / N)
    d = np.array([250 * N])
    np.testing.assert_allclose(
        features(a, p, d, [60, 140]),
        features(a[:251], p[:251], d, [60, 140]),
        equal_nan=True,
    )
    assert labels(a, p, d, 60).ret.iloc[0] == pytest.approx(
        (p[311] / p[251] - 1) * 10000
    )


def fixture_params():
    return {'legacy_lot': 10, 'iterations': 120, 'threads': 4, 'capital': 1000000, 'weak': 0.5, 'strong': 1.2, 'fallback': 'deny', 'min_episodes': 20, 'quantiles': [0, 0.15, 0.3, 0.5, 0.7], 'targets': [1, 0.85, 0.7, 0.5, 0.3]}


def test_integration():
    rid = main("smoke", "forecast", options=fixture_params())
    main("smoke", "gate", rid, options=fixture_params())
    root = ROOT / "models/mark_8/volatility/TOY" / rid / "fold_0"
    f = DIR / "results" / rid / "fold_0"
    fills = pd.read_parquet(f / "fills.parquet")
    np.testing.assert_allclose(fills.fee, fills.turnover * fills.cost / 20000)
    assert (fills.filled_ts_ns >= fills.submitted_ts_ns).all()
    z = pd.read_parquet(f / "forecasts_oof.parquet")
    r = z.iloc[410].to_dict()
    a, b = synthetic()[1][r["session_date"]]
    i = a.searchsorted(r["decision_ts_ns"], "right")
    r["price_observed"] = b[i - 1]
    m = predict_snapshot(
        r,
        a[:i],
        b[:i],
        read(root / "manifest.json"),
        joblib.load(root / "train.joblib"),
        read(root / "thresholds.json")["challenger"]["forecast"],
    )
    for k in [
        "sigma_clock_bps",
        "sigma_event_bps",
        "p_long",
        "p_short",
        "efficiency_pred",
    ]:
        assert m[k] == pytest.approx(r[k])


def test_full_contract(tmp_path):
    from src.agents.volatility.mark3_run import save, sha

    ticker, tape, folds = synthetic()
    c, z = folds[0]
    c["policy"] = dict(
        mode="utility", params=dict(step=0.25, band=0.1, edge=2.0, risk=1.0)
    )
    files = {}
    for day, (a, p) in tape.items():
        files[day] = day + ".npz"
        np.savez(tmp_path / files[day], t=a, p=p)
    z = z.assign(
        instrument=ticker,
        H_seconds=595,
        W_trades=1245,
        fold_id="0",
        model_sha256="0" * 64,
        schema_version=1,
        cost_model_id="rt6",
        exchange_ts_ns=z.decision_ts_ns,
        available_ts_ns=z.decision_ts_ns,
    )
    f = tmp_path / "tf.parquet"
    z.to_parquet(f)
    c.update(
        forecast=f.name,
        forecast_sha256=sha(f),
        model_sha256="0" * 64,
        trained_through=max(c["train"]),
    )
    j = tmp_path / "input.json"
    from src.tradeflow import session_clock as clock
    save(j, dict(session_contract=clock.contract(),instrument=ticker, tape=files, folds=[c], development_end=max(tape)))
    cfg = fixture_params() | dict(
        input=str(j), iterations=5, quantiles=[0, 0.5]
    )
    rid = main("full", options=cfg)
    assert len(pd.read_csv(DIR / "results" / rid / "joint_fold_comparison.csv")) == 12
