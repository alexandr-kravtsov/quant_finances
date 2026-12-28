"""Fast checks of Mark 8 only. No account, external market data or live access."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.agents.tradeflow import mark8_forecast as fore
from src.agents.tradeflow.mark8_compare import choose, continuous_params, paired_score
from src.agents.tradeflow.mark8_policy import NS, Event, Policy, variants
from src.agents.tradeflow.mark8_rank import HOME, load, published, rank
from src.agents.tradeflow.mark8_replay import gated, run, sessions


def fixture_params():
    return {'base_commit': 'd735842d97dab91803cbc9d9b1ccc7aa9a6f23f5', 'tickers': ['GAZP', 'ROSN', 'SMLT', 'VTBR', 'YDEX', 'MAGN'], 'calendar': 'per_symbol', 'wf_runs': {}, 'development_end': '2026-12-20', 'capital': 1000000, 'costs': [6, 8, 12], 'cutoff_msk': 'penultimate', 'min_fills': 20, 'min_days': 3, 'min_episodes': 10, 'min_retention': 0.2, 'max_dd': 0.1, 'reference_trial': {}, 'target_trials': {}, 'legacy_n': 6, 'threads': 4, 'seed': 13, 'state_theta_default': 1.8, 'min_dependency_days': 5, 'allow_refit': True, 'gate_dir': None, 'lot_sizes': {'GAZP': 10, 'ROSN': 1, 'SMLT': 1, 'VTBR': 1, 'YDEX': 1, 'SYN': 1, 'MAGN': 10}, 'entry_budget': 0.998, 'paired_search': True, 'search_budget': 10, 'bootstrap_draws': 1000, 'trace_stress': False, 'open_tolerance_sec': 120, 'minimum_train_sessions': 15, 'consensus_peer': {'SYN': 1}, 'require_resolved_A': True, 'research_symbol': 'ROSN'}


def signal(s, t=1, mu=12):
    return Event(f"SYN:{t * NS}:0", t * NS, t * NS, 0.4 - 0.1 * s, 0.2, 0.4 + 0.1 * s, mu, 0.2)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("strength,expected", [(0.5, "HOLD"), (1.1, "CLOSE"), (2, "REVERSE")])
def test_symmetric(side, strength, expected):
    a = Policy().decide(signal(-side * strength), 10 * side, 0.8 * side)
    assert a.action == expected
    if expected == "HOLD":
        assert a.base_target_weight is None


@pytest.mark.parametrize("denial", [{"gate": False}, {"capacity": False}])
def test_veto_exits(denial):
    a = Policy().decide(signal(-2), 2, 0.5, **denial)
    assert a.action == "CLOSE" and a.denied and a.base_target_weight == 0
    assert Policy().decide(signal(2), 2, 0.5, **denial).action == "HOLD"


def test_duplicate_expired_and_forced():
    p = Policy()
    assert p.decide(signal(2), 0, 0).action == "OPEN_LONG"
    assert p.decide(signal(2), 0, 0).reason == "duplicate"
    assert p.decide(signal(2, 2), 0, 0, now=8 * NS).action == "FLAT"
    assert p.decide(signal(2, 3), 0, 0, now=8 * NS).action == "OPEN_LONG"
    a = p.decide(replace(signal(2), ready=False), -4, -1, gate=False, cutoff=True, now=100 * NS)
    assert a.action == "CLOSE" and a.risk_forced and a.reason == "cutoff"


def test_reduce_only_after_real_fill_and_never_repeat():
    p = Policy(weak="reduce")
    assert p.decide(signal(-0.5), 12, 0.8).action == "REDUCE"
    assert p.decide(signal(-0.5, 2), 12, 0.8).action == "REDUCE"
    p.filled(12, 6, 3 * NS, 0.4)
    assert p.decide(signal(-0.5, 4), 6, 0.4).action == "HOLD"
    p.filled(6, 0, 5 * NS, 0)
    p.filled(0, -10, 6 * NS, -0.8)
    assert p.decide(signal(0.5, 7), -10, -0.8).action == "REDUCE"


def test_confirmation_resets_and_cooldown():
    p = Policy(confirm=2, timeout=10)
    for e in [
        signal(2),
        signal(2, 20),
        signal(-2, 21),
        replace(signal(-2, 22), ready=False),
        signal(-2, 23),
    ]:
        assert p.decide(e, 0, 0).action == "FLAT"
    assert p.decide(signal(-2, 24), 0, 0).action == "OPEN_SHORT"
    p.reset()
    assert p.decide(signal(-2, 24), 0, 0).action == "FLAT"
    p = Policy(cooldown=10)
    p.filled(2, 0, NS, 0, -1.0)
    assert p.decide(signal(2, 2), 0, 0).reason == "cooldown"
    assert p.decide(signal(2, 11), 0, 0).action == "OPEN_LONG"


def test_classifier_regressor():
    assert Policy(agreement=True).decide(signal(2, mu=-4), 0, 0).denied
    assert Policy(margin=0).decide(signal(-2, mu=-6), 0, 0).denied
    assert Policy(agreement=True, margin=0).decide(signal(-2, mu=-7), 0, 0).action == "OPEN_SHORT"
    assert Policy().decide(replace(signal(2), available_ts_ns=NS + 1), 0, 0).reason == "invalid"


def test_grid():
    a = variants(1.8, 595)
    assert 8 <= len(a) <= 12
    assert all(v["entry"] == 1.8 and v["reverse"] >= v["close"] for v in a.values())
    for y in [0, 0.5, 1]:
        k = continuous_params(1.8, 595, 1.25, y)
        assert k["reverse"] >= k["close"]


def mini():
    day = "2026-01-05"
    start = pd.Timestamp(day + " 07:00", tz="Europe/Moscow").value
    t = start + NS * np.array([0, 1, 2, 5, 6, 7, 57600], dtype=np.int64)
    prices = np.array([100.0, 100.0, 99.0, 101.0, 101.0, 100.0, 102.0])
    raw = {day: (t, prices)}
    rows = []
    for i, s in [(0, -2), (3, 2)]:
        z = signal(s)
        rows.append(
            {
                "event_id": str(i),
                "session_date": day,
                "price_observed": prices[i],
                "instrument": "SYN",
                "decision_ts_ns": t[i],
                "available_ts_ns": t[i],
                "ready": False,
                "ready_w": False,
                "seq": 0,
                "p_down": z.p_down,
                "p_up": z.p_up,
                "p_flat": z.p_flat,
                "signal_scale": 0.2,
                "mu_bps": 10.0,
                "trade_rate": 2.0,
                "spread_proxy_bps": 0.0,
                "gap_bps": 0.0,
                "regime_id": -1,
                "history_trades": 40,
                "H_seconds": 5,
                "peer_sign": 1,
            }
        )
    return day, raw, pd.DataFrame(rows), dict(fixture_params(), exit_mode="observed23")


def test_same_event_gate_and_ns_precision():
    _, _, f, _ = mini()
    g = f.assign(ready=True, allow_new_risk=True, reason="test").iloc[[0]].copy()
    assert gated(f, g)[0].tolist() == [True, False]
    g.available_ts_ns += 1
    assert not gated(f, g)[0].any()
    g.available_ts_ns -= 1
    g.H_seconds += 1
    assert not gated(f, g)[0].any()
    with pytest.raises(ValueError):
        gated(f, pd.concat([g, g]))


def test_short_pnl_reversal_costs_and_mtm():
    day, raw, f, c = mini()
    r = run(sessions(f, raw, [day], c), c, {}, "unchanged", 6.0, 1, True)
    j = r.fills
    assert (
        list(j.q_after.eq(0)) == [False, True, False, True]
        and j.filled_ts_ns.iloc[1] == j.filled_ts_ns.iloc[2]
    )
    assert len(r.episodes) == 2 and r.episodes.gross.iloc[0] == pytest.approx(
        -abs(j.delta_lots.iloc[0]), abs=1e-8
    )
    assert np.isclose(j.notional.sum() * 0.0003, r.metrics["fees"])
    assert np.isclose(j.net.sum(), r.metrics["net"]) and not float(r.metrics["net"]).is_integer()
    assert np.isclose(r.mtm.mtm_net.sum(), r.episodes.net.sum())
    assert r.episodes.mfe_rub.iloc[0] > 0
    assert r.metrics["reversals"] == 1 and r.metrics["closes"] == 1


def test_missing_cutoff_never_fabricates_exit():
    day, raw, f, c = mini()
    raw[day] = tuple(a[:-1] for a in raw[day])
    r = run(sessions(f, raw, [day, "2026-01-06"], c), c, {}, "unchanged", 6.0, 1)
    assert r.metrics["unresolved_days"] == 2 and r.metrics["missing_days"] == 1
    assert not r.episodes.closed.iloc[-1] and "cutoff" not in set(r.fills.reason)
    assert len(r.days) == 2 and r.days.daily_return.iloc[-1] == 0


def test_time_and_peer_do_not_rewrite_positions():
    day, raw, f, c = mini()
    for name in ["after_0715", "wait_w", "wait_full"]:
        assert run(sessions(f, raw, [day], c), c, {}, name, 6.0, 1).fills.empty
    f["peer_sign"] = -1
    r = run(sessions(f, raw, [day], c), c, {}, "consensus", 6.0, 1, True)
    assert len(r.fills) == 2 and r.fills.q_after.iloc[-1] == 0 and r.metrics["denied"] == 1
    assert r.trace.reason.iloc[1] == "peer_disagreement"


def test_no_future_quantity_or_expired_fill():
    day, raw, f, c = mini()
    f = f.iloc[:1]
    fills = []
    for price in [100.0, 99.0]:
        raw[day][1][1] = price
        fills.append(
            run(sessions(f, raw, [day], c), c, {}, "unchanged", 6.0, 1).fills.delta_lots.iloc[0]
        )
    assert fills[0] == fills[1]
    raw[day] = tuple(z[[0, 4, 5, 6]] for z in raw[day])
    assert run(sessions(f, raw, [day], c), c, {}, "unchanged", 6.0, 1).fills.empty


def test_rank_and_flat():
    c = fixture_params()
    rows = []
    for i, rs in enumerate(
        [
            [0.04, 0.04, -0.015],
            [0.02, 0.02, 0.02],
            [0.2, 0.2, -1],
            [-0.1, -0.1, -0.1],
            [0.02, 0.02, 0.02],
        ]
    ):
        for j, r in enumerate(rs):
            rows.append(
                {
                    "trial": i,
                    "window": 500 + i,
                    "horizon": 10,
                    "variant": "base",
                    "fold": j,
                    "days": 7,
                    "b_return": r,
                    "b_drawdown": -0.01,
                    "b_traded_days": 6,
                    "b_fills": 21,
                    "b_episodes": 11,
                    "b_turnover": 10 - i,
                    "old_score": 0,
                }
            )
    ranked = rank(pd.DataFrame(rows), c, 0)
    assert list(ranked.head(2).trial) == [4, 1]
    assert not ranked.query("trial in [2,3]").eligible.any()
    with pytest.raises(ValueError):
        rank(pd.DataFrame(rows[:-1]), c, 0)


def test_stale_published_selection_is_ineligible(tmp_path, monkeypatch):
    from src.agents.tradeflow import mark8_rank as ranking
    from src.tradeflow import session_clock as clock
    p = clock.scope(tmp_path) / "GAZP/01_walkforward/old"
    p.mkdir(parents=True)
    (p / "folds.csv").touch()
    (p / "selection.json").write_text('{"selected": {"trial": 53}}')
    monkeypatch.setattr(ranking, "WF", tmp_path)
    c = fixture_params()
    assert published("GAZP", c) is None
    with pytest.raises(clock.MissingClose):
        published("GAZP", dict(c, wf_runs={"GAZP": "old"}))


def test_disjoint_folds():
    bad = {"train": ["2020-01-01"], "validation_a": ["2020-01-02"], "validation_b": ["2020-01-02"]}
    with pytest.raises(ValueError):
        fore.validate_splits([bad], "2020-01-10")


def test_no_b_in_calibration():
    day, raw, f, c = mini()
    with pytest.raises(ValueError, match="Only validation A"):
        choose(sessions(f, raw, [day], c), {"split": {"validation_a": ["2020-01-01"]}}, c, 1)


def test_single_outlier_cannot_promote():
    from types import SimpleNamespace as Obj

    a = Obj(
        days=pd.DataFrame({"day": [1, 2, 3, 4], "daily_return": [0.5, -0.001, -0.002, 0.0]}),
        metrics={
            "episodes": 50,
            "traded_days": 4,
            "fills": 60,
            "drawdown": -0.04,
            "missing_days": 0,
            "total_return": 0.49,
            "turnover": 1.0,
        },
    )
    b = Obj(days=a.days.assign(daily_return=0.0), metrics=a.metrics)
    assert paired_score(a, b, fixture_params())[0] == 0


def test_model_roundtrip_and_past_only(tmp_path):
    c = fixture_params()
    c.update(run_id="unit", min_days=1, min_fills=1, min_episodes=1, min_retention=0)
    fore.train("SYN", c, tmp_path)
    folder = tmp_path / "fit/trial_1/fold_0"
    expected = pd.read_parquet(folder / "B.parquet")
    assert not {"entry_price", "last_price", "entry_ts", "end_ns", "r", "session_end"}.intersection(
        expected
    )
    assert expected.event_id.is_unique
    raw = fore.smoke_raw(c["seed"])
    cutoff = expected.session_date.iloc[0]
    subset = {day: v for day, v in raw.items() if day <= cutoff}
    out = fore.score_bundle(folder, subset)
    cols = ["p_down", "p_up", "p_flat", "mu_bps", "s", "regime_id"]
    np.testing.assert_allclose(
        out[out.session_date == cutoff][cols], expected[expected.session_date == cutoff][cols], atol=1e-8
    )
    with (folder / "model.pkl").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="hash mismatch"):
        fore.read_bundle(folder)


def test_checkpoint_reuse_per_fold(tmp_path, monkeypatch):
    cfg = fixture_params()
    cfg.update(run_id="unit", min_days=1, min_fills=1, min_episodes=1, min_retention=0)
    cfg["reference_trial"]["SYN"] = 1
    cfg["target_trials"]["SYN"] = [1, 2]
    base = tmp_path / "base"
    fore.train("SYN", cfg, base)
    info = load(base / "fit/split.json")
    folds = info["folds"]
    published = pd.read_csv(base / "fit/fold_metrics.csv")
    info["development_raw_hash"] = info["raw_sha256"]
    info["run_id"] = "test_cache"
    info["best_active"] = {"trial": 1}
    f = base / "fit/trial_1/fold_0"
    fore.save(
        base / "config.json",
        dict(folds=folds, ticker="SYN", cost=6, **load(f / "manifest.json")["params"]),
    )
    for r in published.itertuples():
        folder = base / f"fit/trial_{r.trial}/fold_{r.fold}"
        _, model = fore.read_bundle(folder)
        cp = base / f"checkpoints/w{r.window}_h{r.horizon}/fold{r.fold}"
        cp.mkdir(parents=True)
        for part, name in zip(model["pair"], ["classifier", "regressor"]):
            part.save_model(str(cp / (name + ".cbm")))
    monkeypatch.setattr(fore, "plan", lambda *_: (folds, (base, info, published)))
    monkeypatch.setattr(fore.data, "fit_pair", lambda *_: pytest.fail("Unexpected training"))
    replay = tmp_path / "replayed"
    fore.train("SYN", cfg, replay)
    assert pd.read_csv(replay / "fit/fold_metrics.csv").parity.eq("match").all()


def test_paired_search_budget_and_control(tmp_path):
    day, raw, f, c = mini()
    c.update(
        paired_search=True, search_budget=8, min_days=1, min_fills=1, min_episodes=1, min_retention=0
    )
    dates = [day, "2026-01-06"]
    m = {
        "H_seconds": 5,
        "fold_id": 0,
        "split": {"validation_a": dates},
        "policy": {"mode": "reverse", "params": {"threshold": 1.0}, "scale": 0.2},
    }
    winners, table = choose(sessions(f, raw, dates, c), m, c, 1)
    groups = pd.DataFrame(table).groupby("group").size()
    assert groups["tpe_A"] == groups["stratified_A"] == 8
    assert all(v["chosen"] == "unchanged" for v in winners.values())


def test_two_direction_gate_and_no_reversal_after_veto():
    day, raw, f, c = mini()
    g = f.assign(
        ready=True,
        allow_new_risk=False,
        allow_short=True,
        allow_long=False,
        reason="by_side",
        why_short="PASS",
        why_long="VETO",
    )
    rep = run(sessions(f, raw, [day], c, g), c, {}, "vol", 6, 1, True, True)
    assert list(rep.fills.side) == ["SELL", "BUY"]
    assert list(rep.trace.action) == ["OPEN_SHORT", "CLOSE"]
    assert rep.trace.iloc[1].reason == "VETO" and rep.trace.iloc[1].denied
    g.available_ts_ns += 1
    assert run(sessions(f, raw, [day], c, g), c, {}, "vol", 6, 1, True, True).fills.empty
    g.available_ts_ns -= 1
    g.instrument = "wrong"
    assert run(sessions(f, raw, [day], c, g), c, {}, "vol", 6, 1, True, True).fills.empty


def test_vol_input_train_snapshots_and_hashes(tmp_path):
    from src.agents.tradeflow.mark8_volatility import export_input

    c = fixture_params()
    c.update(run_id="test", min_days=1, min_fills=1, min_episodes=1, min_retention=0, max_dd=0.9)
    fore.train("SYN", c, tmp_path)
    target = tmp_path / "adapter"
    doc = export_input(tmp_path, c, "SYN", target)
    assert len(doc["folds"]) == 2 and doc["synthetic"]
    for rec in doc["folds"]:
        path = target / rec["forecast"]
        assert fore.sha(path) == rec["forecast_sha256"]
        f = pd.read_parquet(path)
        train = f[f.session_date.isin(rec["train"])]
        assert not train.empty and not train.ready.any()
        assert train[["p_up", "mu_bps", "p_flat", "p_down"]].isna().all().all()
        assert f.event_id.is_unique and f.cost_model_id.eq("rt6").all()
        assert f.loc[f.session_date.isin(rec["B"]), "p_up"].notna().all()
        assert rec["trained_through"] < min(rec["A"]) < min(rec["B"])
        assert not {"r", "session_end", "entry_ts", "entry_price", "last_price"}.intersection(f)
    with pytest.raises(FileExistsError):
        export_input(tmp_path, c, "SYN", target)


def test_published_cutoff_diagnostics_if_available(tmp_path):
    from src.agents.tradeflow.mark8_reports import observed_141

    c = fixture_params()
    p = HOME.parent / "mark_7/outputs/GAZP/01_walkforward" / "d8095b4c12a81ecf"
    if not (p / "best_fold0_cutoff_diagnostics.csv").exists():
        pytest.skip("No legacy cutoff diagnostics")
    observed_141(p, tmp_path, c)
    audit = load(tmp_path / "audit.json")
    assert (
        audit["days"],
        audit["first_short"],
        audit["cutoff_tick_5s_days"],
        audit["legacy_early_day_end_days"],
    ) == (21, 21, 5, 13)
