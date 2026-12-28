"""Train-only fold models and causal forecast snapshots using the Mark 7 implementation."""

import hashlib
import json
import pickle
import platform
import shutil
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import sklearn

from src.tradeflow import mark7_data as data
from src.tradeflow import mark7_execution as ex
from src.tradeflow.mark7_regimes import hysteresis

from .mark8_rank import ROOT, legacy, load, output, published, rank, save

NS = 10**9
ZONE = "Europe/Moscow"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_splits(folds, end):
    seen = set()
    for sp in folds:
        days = sp["train"] + sp["validation_a"] + sp["validation_b"]
        if (
            not all(sp[k] for k in ("train", "validation_a", "validation_b"))
            or days != sorted(set(days))
            or max(days) > end
            or seen.intersection(sp["validation_b"])
        ):
            raise ValueError("Invalid or overlapping calendar")
        seen.update(sp["validation_b"])


def snapshots(d, raw, w, z):
    """No execution fields and no outcomes. Historical arrival clock is a zero-lag proxy."""
    v = d[
        [
            "day",
            "ts",
            "price",
            "regime",
            "smooth60",
            "activity_25",
            "tfi_25",
            "absorption",
            *data.CLUSTER_COLS,
        ]
    ].copy()
    v = v.rename(
        columns={
            "day": "session_date",
            "price": "price_observed",
            "regime": "regime_raw",
            "activity_25": "trade_rate",
        }
    )
    v["decision_ts_ns"] = v.pop("ts").to_numpy(dtype="datetime64[ns]").astype("int64")
    for key in ["exchange_ts_ns", "received_ts_ns", "available_ts_ns"]:
        v[key] = v.decision_ts_ns
    v["seq"] = 0
    v["event_id"] = d.ticker.astype(str) + ":" + v.decision_ts_ns.astype(str) + ":0"
    if not v.event_id.is_unique:
        raise ValueError("Duplicate event")
    probs = d[[f"share{k}_e60" for k in range(4)]].to_numpy(dtype=float)
    v[[f"regime_p{k}" for k in range(4)]] = probs
    v["regime_id"] = hysteresis(probs, d.day)
    v["unknown"] = v.regime_id.eq(-1)
    dates = sorted(raw)
    counts = []
    spreads = []
    gaps = []
    for day, g in v.groupby("session_date", sort=False):
        t, p, *_ = raw[day]
        i = np.searchsorted(t, g.decision_ts_ns.to_numpy(), "right")
        counts.extend(i)
        # 25 trailing trade-to-trade changes, not a quoted spread.
        proxy = pd.Series(p).pct_change().abs().rolling(25, min_periods=5).mean() * 10000
        spreads.extend(proxy.to_numpy()[i - 1])
        n = dates.index(day)
        gap = 1e4 * (p[0] / raw[dates[n - 1]][1][-1] - 1) if n else np.nan
        gaps.extend([gap] * len(g))
    v["history_trades"] = counts
    v["ready_w"] = (v.history_trades >= w) & z[
        ["move", "tfi", "activity", "count", "concentration", "impact", "persistence"]
    ].notna().all(axis=1)
    v["ready"] = v.history_trades.ge(2 * w) & np.isfinite(z[data.ORDER].values).all(axis=1)
    v["spread_proxy_bps"] = spreads
    v["gap_bps"] = gaps
    return v


def contract(v, pp, mu, meta, role):
    if (
        not np.all(np.isfinite(pp))
        or (pp < 0).any()
        or not np.allclose(pp.sum(1), 1)
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Invalid predictions")
    pol = meta["policy"]
    if not np.isfinite(pol["scale"]) or pol["scale"] <= 0:
        raise ValueError("Bad scale")
    v = v.copy()
    v[["p_down", "p_flat", "p_up"]] = pp
    v["mu_bps"] = mu
    v["signal_scale"] = pol["scale"]
    v["s0"] = v.p_up - v.p_down
    v["s"] = v.s0 / v.signal_scale
    for key in [
        "instrument",
        "fold_id",
        "run_id",
        "schema_version",
        "feature_version",
        "source",
        "model_sha256",
        "W_trades",
        "H_seconds",
        "cost_model_id",
        "trial",
    ]:
        v[key] = meta[key]
    v["split"] = role
    v["ref_config"] = json.dumps(pol, sort_keys=True)
    return v


def read_bundle(folder, *, archive_diagnostic=False):
    """Use only the locally generated, trusted run directory."""
    folder = Path(folder)
    m = load(folder / "manifest.json")
    if not archive_diagnostic:
        data.clock.require(m,folder)
    if (
        m["schema_version"] != 1
        or m["feature_version"] != "mark7_flow_ewma60"
        or m["class_order"] != ["down", "flat", "up"]
    ):
        raise ValueError("Invalid TradeForecast version")
    if sha(folder / "model.pkl") != m["model_sha256"]:
        raise ValueError("Bundle hash mismatch")
    b = pickle.loads((folder / "model.pkl").read_bytes())
    if (b["w"], b["h"], b["names"], b["instrument"], b["trial"], b["fold"]) != (
        m["W_trades"],
        m["H_seconds"],
        m["feature_order"],
        m["instrument"],
        m["trial"],
        m["fold_id"],
    ):
        raise ValueError("Model identity differs")
    return m, b


def score_bundle(folder, raw, *, archive_diagnostic=False):
    """Batch reference for a supplied historical prefix with previous sessions. No labels needed."""
    m, b = read_bundle(folder, archive_diagnostic=archive_diagnostic)
    d = data.build_base(raw, m["instrument"])
    pieces = []
    for day, g in d.groupby("day", sort=False):
        t, p, q, s = raw[day]
        ix = np.searchsorted(t, g.ts.to_numpy(dtype="datetime64[ns]").astype("int64"), "right") - 1
        z = data.window_features(t, p, q, s, b["w"], ix)
        z.index = g.index
        pieces.append(z)
    z = pd.concat(pieces)
    X, names = data.feature_matrix(d, z, b["clusters"])
    if names != b["names"]:
        raise ValueError("Unexpected features")
    v = snapshots(d, raw, b["w"], z)
    pp, mu = data.predict_pair(b["pair"], X)
    return contract(v, pp, mu, m, "reference")


def smoke_raw(seed):
    """A small test tape, not a market or performance simulation."""
    rng = np.random.default_rng(seed)
    raw = {}
    for day in pd.bdate_range("2026-01-05", periods=13).strftime("%Y-%m-%d"):
        t0 = pd.Timestamp(day, tz=ZONE).value
        sec = np.r_[
            np.arange(7 * 3600, 7 * 3600 + 1320),
            np.arange(10 * 3600, 10 * 3600 + 360),
            np.arange(14 * 3600, 14 * 3600 + 250),
            np.arange(67200, 67500),
            np.arange(82560, 82804),
        ]
        s = rng.choice([-1, 1], len(sec)).astype("int8")
        p = 100 * np.exp(np.cumsum(rng.normal(0, 0.00038, len(s)) + 0.00018 * np.sin(sec / 27)))
        raw[day] = (t0 + sec.astype("int64") * NS, p, rng.integers(1, 80, len(p)).astype(float), s)
    return raw


def raw_for(symbol, c):
    if symbol == "SYN":
        return smoke_raw(c["seed"])
    return data.load_raw(ROOT, symbol, c["development_end"])


def plan(symbol, c):
    if symbol == "SYN":
        days = sorted(smoke_raw(c["seed"]))[1:]
        return data.folds_for(days, 5, 2, 2, 2), None
    active = published(symbol, c)
    if active is None:
        raise FileNotFoundError(f"{symbol} — для {data.clock.mode()} нет завершённого отбора Mark 7. "
            f"Запустите 01_robust_trial_selection.ipynb с RUN_WALK_FORWARD=True для {symbol}. "
            "Проверьте 01_walkforward/<id>/selection.json, training.json, trials.csv и folds.csv.")
    return active[1]["folds"], active


def calibrate_legacy(core, f, dates, meta, c):
    # Fixed, small A-only menu. W/H tied to legacy candidates, with fold-specific fits.
    prep = ex.prepare_with_signals(core, f)
    scale = max(prep[1]["signal_q90"], 1e-8)
    grid = [(meta["policy"], meta["policy_params"])] + [
        (m, {"threshold": a}) for a in (1.25, 1.8) for m in ["reverse", "close_only"]
    ]
    scored = []
    for mode, params in grid:
        pol = {"mode": mode, "params": params, "scale": scale, "stop_bps": 0, "take_bps": 0}
        r, days = ex.score_policy(core, prep, pol, 6.0, dates, True)
        if days is None or r["fills"] < c["min_fills"] or r["traded_days"] < c["min_days"]:
            continue
        logs = np.log1p(days["return"].to_numpy())
        scored.append(((logs.sum() - logs.max(), logs.sum(), -abs(r["drawdown"]), -r["turnover"]), pol))
    return (
        max(scored, key=lambda a: a[0])[1]
        if scored
        else {"mode": "flat", "params": {}, "scale": scale, "stop_bps": 0, "take_bps": 0}
    )


def legacy_policy(meta):
    return {
        "mode": meta["policy"],
        "params": meta["policy_params"],
        "scale": meta["signal_scale"],
        "stop_bps": 0.0,
        "take_bps": 0.0,
    }


def export_fold(
    folder,
    d,
    v,
    z,
    cl,
    sp,
    symbol,
    trial,
    fi,
    w,
    h,
    cache,
    pol,
    params,
    c,
    raw_hash,
    origin,
    expected=None,
    package=None,
):
    """The OOF files deliberately exclude fill timestamps/prices, labels and session end."""
    folder.mkdir(parents=True, exist_ok=False)
    mask = data.purged_mask(d, z, sp["train"], sp["validation_a"][0])
    if expected is not None and mask.sum() != expected.train_n:
        raise ValueError("Training sample differs from Mark 7")
    X, names = data.feature_matrix(d, z, cl)
    if cache is not None and all((cache / f).exists() for f in ("classifier.cbm", "regressor.cbm")):
        a, b = catboost.CatBoostClassifier(), catboost.CatBoostRegressor()
        a.load_model(str(cache / "classifier.cbm"))
        b.load_model(str(cache / "regressor.cbm"))
        pair = (a, b)
        method = "Mark7 checkpoint"
    else:
        if not c["allow_refit"] and symbol != "SYN":
            raise FileNotFoundError("Missing fold weights; allow_refit=false")
        pair = data.fit_pair(
            X,
            z.r.to_numpy(float),
            mask,
            c["threads"],
            params["seed"],
            params["clf_params"],
            params["reg_params"],
        )
        method = "targeted fit"
    if list(pair[0].classes_) != [0, 1, 2] or any(len(m.feature_names_) != len(names) for m in pair):
        raise ValueError("Class or feature mismatch")
    model = {
        "pair": pair,
        "clusters": cl,
        "names": names,
        "w": w,
        "h": h,
        "instrument": symbol,
        "trial": trial,
        "fold": fi,
    }
    file = folder / "model.pkl"
    file.write_bytes(pickle.dumps(model, protocol=5))
    core = data.load_core(ROOT)
    results = {}
    for role, period in [("A", "validation_a"), ("B", "validation_b")]:
        dates = sp[period]
        use = d.day.isin(dates).to_numpy()
        if not use.any():
            raise ValueError("No events on " + role)
        pp, mu = data.predict_pair(pair, X[use])
        f = data.forecast(d.loc[use], pp, mu, w, h, c["run_id"])
        if role == "A":
            if pol is None:
                pol = calibrate_legacy(core, f, dates, package, c)
            meta = {
                "instrument": symbol,
                "schema_version": 1,
                "run_id": c["run_id"],
                "source": "synthetic" if symbol == "SYN" else "historical_proxy",
                "trial": trial,
                "fold_id": fi,
                "W_trades": w,
                "H_seconds": h,
                "policy": pol,
                "method": method,
                "session_contract": data.clock.contract(),
                "ref_run": origin,
                "feature_version": "mark7_flow_ewma60",
                "classification": "down,flat,up",
                "probability_source": "global CatBoost",
                "unknown_behavior": "global",
                "regime_filter": "EWMA60 enter .55, margin .12, exit .35",
                "history_sessions": 5,
                "feature_ready_rule": "history >= 2W and finite dynamic features",
                "feature_order": names,
                "class_order": ["down", "flat", "up"],
                "label_bps": data.LABEL_BPS,
                "training_through": sp["train"][-1],
                "training_n": int(mask.sum()),
                "split": sp,
                "development_end": c["development_end"],
                "model_sha256": sha(file),
                "model_file": "model.pkl",
                "cost_model_id": "all_in_6bps_rt",
                "params": params,
                "raw_sha256": raw_hash,
                "lot_size": c["lot_sizes"][symbol],
                "clock_zone": "Europe/Moscow",
                "threshold_history": "previous five valid sessions",
                "clock": "UTC ns, exchange=received=available=decision (zero latency proxy)",
                "step_sec": 5,
                "wait_sec": 5,
                "research_only": True,
                "live_trading_approved": False,
                "versions": {
                    "python": platform.python_version(),
                    "catboost": catboost.__version__,
                    "sklearn": sklearn.__version__,
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                },
            }
        pred = contract(v.loc[use], pp, mu, meta, role)
        dest = folder / f"{role}.parquet"
        pred.to_parquet(dest, index=False, compression="zstd")
        meta[role] = {
            "rows": len(pred),
            "full_ready": int(pred.ready.sum()),
            "unknown": int(pred.unknown.sum()),
            "sha256": sha(dest),
        }
        prep = ex.prepare_with_signals(core, f)
        r, _ = ex.score_policy(core, prep, pol, 6.0, dates)
        results[role] = r
    save(folder / "manifest.json", meta)
    _m, b = read_bundle(folder)
    pp2, mu2 = data.predict_pair(b["pair"], X[use][:20])
    np.testing.assert_allclose(pp2, pp[:20], atol=1e-10)
    np.testing.assert_allclose(mu2, mu[:20], atol=1e-10)
    r = results["B"]
    match = expected is None or (
        abs(expected.b_return - r["total_return"]) < 1e-7
        and expected.b_fills == r["fills"]
        and expected.b_episodes == r["episodes"]
    )
    return {
        "trial": trial,
        "window": w,
        "horizon": h,
        "fold": fi,
        "variant": expected.variant if expected is not None else "base",
        "old_score": expected.old_score if expected is not None else np.nan,
        "policy": json.dumps(pol),
        "days": len(sp["validation_b"]),
        "train_n": mask.sum(),
        "source": method,
        "a_return": results["A"]["total_return"],
        "b_return": r["total_return"],
        "b_drawdown": r["drawdown"],
        "b_objective": r["objective"],
        "b_fills": r["fills"],
        "b_traded_days": r["traded_days"],
        "b_episodes": r["episodes"],
        "b_turnover": r["turnover"],
        "parity": "no_reference" if expected is None else "match" if match else "MISMATCH",
    }


def old_score(g):
    a = g.to_numpy()
    return np.median(a) - 0.25 * np.median(abs(a - np.median(a)))


def train(symbol, c, dest):
    folds, archive = plan(symbol, c)
    validate_splits(folds, c["development_end"])
    raw = raw_for(symbol, c)
    data.clock.preflight(raw, [d for f in folds for key in ("validation_a","validation_b") for d in f[key]])
    fingerprint = data.raw_fingerprint(raw)
    if archive and archive[1]["development_raw_hash"] != fingerprint:
        raise ValueError("История Mark 7 отличается от расчёта Mark 8")
    smoke = symbol == "SYN"
    d = data.build_base(raw, symbol)
    for sp in folds:
        if len(set(d.day) & set(sp["train"])) < (4 if smoke else c["minimum_train_sessions"]):
            raise ValueError(f"{symbol}: insufficient Train coverage")
    package = load(data.clock.model6(ROOT,symbol)) if not smoke and archive is None else None
    if package and archive is None:
        data.clock.require(package, symbol)
    pars = {"seed": c["seed"], "clf_params": data.CLF_PARAMS, "reg_params": data.REG_PARAMS}
    if smoke:
        pars.update(
            clf_params={"iterations": 12, "depth": 4, "learning_rate": 0.18},
            reg_params={"iterations": 12, "depth": 3, "learning_rate": 0.16},
        )
    folder = dest / "fit"
    folder.mkdir(parents=True, exist_ok=False)
    coverage = []
    for i, sp in enumerate(folds):
        for part, dates in sp.items():
            for day in dates:
                coverage.append(
                    {
                        "fold": i,
                        "part": part,
                        "day": day,
                        "raw_trades": len(raw[day][0]) if day in raw else 0,
                        "events": int(d.day.eq(day).sum()),
                    }
                )
    pd.DataFrame(coverage).to_csv(folder / "coverage.csv", index=False)
    save(
        folder / "split.json",
        {
            "session_contract": data.clock.contract(),
            "folds": folds,
            "raw_sha256": fingerprint,
            "instrument": symbol,
            "development_end": c["development_end"],
            "raw_days": sorted(raw),
            "first_observed": min(raw),
            "last_observed": max(raw),
            "reference_available": bool(archive),
        },
    )
    if archive:
        p, info, f = archive
        if fingerprint != info["development_raw_hash"]:
            raise ValueError(
                "Fold raw fingerprint differs. The published calendar/checkpoints must match the tape."
            )
        from .mark8_rank import training_record
        cfg = load(training_record(p))
        if cfg["folds"] != folds or cfg["cost"] != 6 or cfg["ticker"] != symbol:
            raise ValueError("Не совпадают блоки, стоимость оборота или тикер Mark 7")
        pars = {k: cfg[k] for k in pars}
        pars["cluster"] = cfg.get("cluster") or {}
        ref = c["reference_trial"].get(symbol, info["best_active"]["trial"])
        original = rank(f, c, ref)
        ids = list(
            dict.fromkeys(
                c["target_trials"].get(symbol, [])
                + [ref]
                + original.loc[original.eligible, "trial"].head(2).tolist()
            )
        )
        requests = [
            (
                int(i),
                int(f.loc[f.trial == i, "window"].iloc[0]),
                int(f.loc[f.trial == i, "horizon"].iloc[0]),
            )
            for i in ids
        ]
        origin = info["run_id"]
    elif smoke:
        requests = [(1, 45, 20), (2, 75, 30)]
        ref = 1
        origin = "synthetic"
    else:
        if symbol == c["calendar"]:
            raise ValueError("Missing reference archive")
        requests = [(i, int(x.window), int(x.horizon)) for i, x in legacy(symbol, c).iterrows()]
        ref = 0
        origin = "legacy_WF_" + package["run_id"]
    # Unsupervised preprocessing reused within each fold only.
    clusters = [
        data.fit_clusters(d, d.day.isin(sp["train"]), pars["seed"], c["threads"], **pars.get("cluster",{})) for sp in folds
    ]
    rows = []
    for trial, w, h in requests:
        print(f"{symbol} • {trial} • W={w} H={h}", flush=True)
        z = data.scale_data(d, raw, w, h)
        features = snapshots(d, raw, w, z)
        for i, sp in enumerate(folds):
            pol = expected = cache = None
            if archive:
                cache = p / "checkpoints" / f"w{w}_h{h}" / f"fold{i}"
                expected = next(f[(f.trial == trial) & (f.fold == i)].itertuples())
                pol = json.loads(expected.policy)
            elif smoke:
                pol = {
                    "mode": "reverse" if trial == 1 else "close_only",
                    "params": {"threshold": 0.85},
                    "scale": 0.12,
                    "stop_bps": 0,
                    "take_bps": 0,
                }
            elif trial == ref:
                pol = legacy_policy(package)
            rows.append(
                export_fold(
                    folder / f"trial_{trial}/fold_{i}",
                    d,
                    features,
                    z,
                    clusters[i],
                    sp,
                    symbol,
                    trial,
                    i,
                    w,
                    h,
                    cache,
                    pol,
                    pars,
                    c,
                    fingerprint,
                    origin,
                    expected,
                    package,
                )
            )
    tab = pd.DataFrame(rows)
    tab["old_score"] = tab.old_score.fillna(tab.groupby("trial").b_objective.transform(old_score))
    tab.to_csv(folder / "fold_metrics.csv", index=False)
    ranked = rank(tab, c, ref)
    rejected = tab.loc[tab.parity == "MISMATCH", "trial"].unique().tolist()
    if rejected:
        save(
            folder / "mismatch.json",
            {
                "quarantined": rejected,
                "reason": "Reference replay differs. Check library versions and checkpoints. No forward export.",
            },
        )
        raise ValueError(f"{symbol}: replay mismatch {rejected}. See {folder}")
    chosen = output(ranked, folder, symbol + " / targeted WF")
    # Never promote a third scale just because another was not replayed.
    if archive and chosen != original.loc[original.eligible, "trial"].head(2).tolist():
        raise ValueError("Shortlist disagrees with all-scale development ranking")
    study = list(dict.fromkeys(chosen[:1] + [ref] + c["target_trials"].get(symbol, [])))
    save(
        folder / "plan.json",
        {
            "chosen": chosen,
            "study": study,
            "reference": ref,
            "coverage": coverage,
            "archive": bool(archive),
        },
    )
    return ranked


def freeze(dest, model_root, c):
    """Last fold Train fit, A policy, no post-selection refit or warm-start from future."""
    plan = load(dest / "fit/plan.json")
    splits = load(dest / "fit/split.json")
    data.clock.require(splits, dest)
    last = len(splits["folds"]) - 1
    model_root.mkdir(exist_ok=False, parents=True)
    records = []
    for role, trial in zip(["champion", "challenger"], plan["chosen"]):
        f = dest / f"fit/trial_{trial}/fold_{last}"
        m = load(f / "manifest.json")
        bundle = model_root / role
        bundle.mkdir()
        shutil.copyfile(f / "model.pkl", bundle / "model.pkl")
        if sha(bundle / "model.pkl") != m["model_sha256"]:
            raise RuntimeError("Copy failed")
        save(bundle / "manifest.json", m)
        records.append(
            {
                "role": role,
                "trial": trial,
                "model_sha256": m["model_sha256"],
                "manifest": role + "/manifest.json",
                "train_end": m["training_through"],
                "policy": m["policy"],
                "W_trades": m["W_trades"],
                "H_seconds": m["H_seconds"],
            }
        )
    forward = {
        "run_id": c["run_id"],
        "schema_version": 1,
        "development_only": True,
        "not_before_exclusive": c["development_end"],
        "model_selection": "development B",
        "session_contract": data.clock.contract(),
        "policy_fit": "last fold A or original reference",
        "cutoff_msk": c["cutoff_msk"],
        "no_auto_promotion": True,
        "live_trading_approved": False,
        "models": records,
        "default": records[0]["role"] if records else "FLAT",
        "requires_streaming_parity": True,
        "clock": "exchange proxy",
        "execution_assumptions": {
            "entry_budget": c["entry_budget"],
            "lots": c["lot_sizes"],
            "all_in_bps": 6,
        },
        "policy_status": "baseline frozen, overlays diagnostic only",
    }
    save(model_root / "forward_manifest.json", forward)
    save(dest / "forward_manifest.json", forward)
    save(
        dest / "selected_strategy.json",
        {
            "champion": plan["chosen"][0] if records else "FLAT",
            "challenger": plan["chosen"][1] if len(records) > 1 else None,
            "split": splits,
            "models": records,
            "model_root": str(model_root.relative_to(ROOT).as_posix()),
            "scope": "development",
            "live": False,
        },
    )
