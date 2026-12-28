"""Paired experiments. Only A is visible to choose(). B enters once the plan is fixed."""

import json

import numpy as np
import pandas as pd

from .mark8_forecast import data, raw_for, sha
from .mark8_policy import variants
from .mark8_rank import ROOT, load, save
from .mark8_replay import reference, run, sessions, threshold
from .mark8_reports import dependencies, plots, plt


def paired_score(result, base, c):
    """Daily log lift, with each A day removed once. No B readings, no weighted sum."""
    a = result.metrics
    if not result.days.day.equals(base.days.day):
        raise ValueError("Dates differ")
    if len(result.days) < 2:
        raise ValueError("Need at least two A sessions for leave-one-day-out")
    path = np.log1p(result.days.daily_return.values)
    lift = path - np.log1p(base.days.daily_return.values)
    drop = float((lift.sum() - lift.max()) / (len(lift) - 1))
    admissible = (
        a["fills"] >= c["min_fills"]
        and a["traded_days"] >= c["min_days"]
        and a["episodes"] >= max(c["min_episodes"], c["min_retention"] * base.metrics["episodes"])
        and abs(a["drawdown"]) <= c["max_dd"]
        and not a["missing_days"]
        and a.get("eligible_for_selection", True) and base.metrics.get("eligible_for_selection", True)
        and (
            not c.get("require_resolved_A")
            or not (a.get("unresolved_days", 0) or base.metrics.get("unresolved_days", 0))
        )
        and a["total_return"] > 0
        and drop > 0
    )
    return (
        int(admissible),
        float((lift > 0).mean()),
        drop,
        float(np.median(lift)),
        -float(abs(a["drawdown"])),
        -float(a["turnover"]),
    )


def continuous_params(theta, h, x, y, rules=None):
    # Same feasible space and parameterization for both samplers.
    lo = max(1.0, x)
    r = rules or {}
    kw = {"entry": theta, "close": theta*x, "reverse": theta*(lo+(r.get("slow",1.5)-lo)*y), "h": h}
    if r:
        kw.update(timeout=r.get("confirm_timeout",15), ttl=r.get("ttl",5))
    return kw


def choose(stream, meta, c, lot):
    if {s.day for s in stream} != set(meta["split"]["validation_a"]):
        raise ValueError("Only validation A allowed")
    pol = meta["policy"]
    h = meta["H_seconds"]
    theta = threshold(pol, c)
    original = reference(pol, h)
    rules = c.get("rules",{})
    specs = variants(theta, h, rules)
    lower, upper = rules.get("early",.75), rules.get("late",1.25)
    base = run(stream, c, original, "unchanged", 6.0, lot)
    history = []
    cache = {}

    def evaluate(group, name, kw):
        key = json.dumps(kw, sort_keys=True)
        if key not in cache:
            rep = run(stream, c, kw, name, 6.0, lot)
            cache[key] = (paired_score(rep, base, c), rep.metrics)
        objective, metrics = cache[key]
        history.append(
            dict(
                group=group,
                name=name,
                params=key,
                admissible=objective[0],
                positive_day_share=objective[1],
                min_loo_lift=objective[2],
                median_lift=objective[3],
                **metrics,
            )
        )
        return objective

    winners = {}

    def finish(label, choices):
        score, k, opts = max(choices, key=lambda a: a[0])
        winners[label] = {"chosen": k if score[0] else "unchanged", "kw": opts if score[0] else original}

    finish("grid_A", [(evaluate("grid", n, kw), n, kw) for n, kw in specs.items()])
    if c["paired_search"]:
        import optuna

        n = c["search_budget"]
        if not 8 <= n <= 12:
            raise ValueError("Budget must be between 8 and 12")
        seed = c["seed"] + meta["fold_id"]
        # One identical anchor plus stratified centers of n-1 intervals.
        rng = np.random.default_rng(seed)
        xy = [(1.0, 0.5)] + [
            (lower + (upper-lower) * (i + 0.5) / (n - 1), (j + 0.5) / (n - 1))
            for i, j in enumerate(rng.permutation(n - 1))
        ]
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(directions=["maximize"] * 6, sampler=sampler)
        study.enqueue_trial({"x": 1.0, "y": 0.5})
        for group in ("stratified_A", "tpe_A"):
            entries = []
            for j in range(n):
                if group == "tpe_A":
                    trial = study.ask()
                    x, y = trial.suggest_float("x", lower, upper), trial.suggest_float("y", 0.0, 1.0)
                else:
                    x, y = xy[j]
                kw = continuous_params(theta, h, float(x), float(y), rules)
                score = evaluate(group, str(j), kw)
                if group == "tpe_A":
                    study.tell(trial, list(score))
                entries.append((score, str(j), kw))
            finish(group, entries)
    return winners, history


def paired_days(d, keys, c):
    rng = np.random.default_rng(c["seed"])
    out = []
    for (trial, cost), part in d.groupby(["trial", "cost"]):
        pivot = part.pivot(index=["fold", "day"], columns="variant", values="daily_return")
        for left, right in keys:
            if left not in pivot or right not in pivot:
                continue
            log = np.log1p(pivot[left]) - np.log1p(pivot[right])
            if log.isna().any():
                raise ValueError("Paired comparison needs common dates")
            n = c["bootstrap_draws"]
            draws = np.zeros(n)
            # Moving 2-session blocks, circular within a fold. The pair stays together.
            for _, g in log.groupby(level="fold"):
                a = g.to_numpy()
                m = len(a)
                j = rng.integers(0, m, (n, (m + 1) // 2))
                idx = np.stack([j, (j + 1) % m], axis=2).reshape(n, -1)[:, :m]
                draws += a[idx].sum(1)
            lo, hi = np.quantile(draws / len(log), [0.05, 0.95])
            out.append(
                {
                    "trial": trial,
                    "cost": cost,
                    "left": left,
                    "right": right,
                    "days": len(log),
                    "positive_days": (log > 0).sum(),
                    "mean_log_lift": log.mean(),
                    "p05": lo,
                    "p95": hi,
                    "exploratory": True,
                }
            )
    return pd.DataFrame(out)


def write_run(rep, folder, detail):
    folder.mkdir(parents=True, exist_ok=False)
    if detail:
        rep.trace.to_parquet(folder / "action_trace.parquet", index=False, compression="zstd")
    for key in ["episodes", "fills"]:
        frame = getattr(rep, key)
        if frame.empty:
            frame = pd.DataFrame(columns=["event_id", "day", "net"])
        frame.to_csv(folder / f"{key}.csv", index=False)
    return folder


def stream_for(raw, dates, folder, split, meta, c, peer=None):
    p = folder / f"{split}.parquet"
    if sha(p) != meta[split]["sha256"]:
        raise ValueError("Forecast hash changed")
    f = pd.read_parquet(p)
    if not (
        f.model_sha256.eq(meta["model_sha256"]) & f.split.eq(split) & f.session_date.isin(dates)
    ).all():
        raise ValueError("Forecast identity mismatch")
    if peer is not None:
        pm = load(peer / "manifest.json")
        file = peer / f"{split}.parquet"
        if (
            sha(file) != pm[split]["sha256"]
            or pm["split"] != meta["split"]
            or pm["raw_sha256"] != meta["raw_sha256"]
            or pm["instrument"] != meta["instrument"]
        ):
            raise ValueError("Peer split mismatch")
        other = pd.read_parquet(
            file, columns=["event_id", "decision_ts_ns", "available_ts_ns", "s0", "model_sha256"]
        )
        if not other.model_sha256.eq(pm["model_sha256"]).all() or not other.event_id.is_unique:
            raise ValueError("Invalid peer")
        if not other.event_id.equals(f.event_id) or not other.decision_ts_ns.equals(f.decision_ts_ns):
            raise ValueError("Peer clock mismatch")
        f["peer_sign"] = np.where(other.available_ts_ns <= f.decision_ts_ns, np.sign(other.s0), 0)
    gate = None
    if c["gate_dir"] and split == "B":
        gate_file = ROOT / c["gate_dir"] / meta["instrument"] / folder.parent.name / folder.name / p.name
        # A missing optional gate file disables incremental exposure only on gated paths.
        if gate_file.exists():
            gate = pd.read_parquet(gate_file)
        else:
            gate = pd.DataFrame(
                {
                    "event_id": f.event_id,
                    "decision_ts_ns": f.decision_ts_ns,
                    "H_seconds": f.H_seconds,
                    "available_ts_ns": f.decision_ts_ns,
                    "ready": False,
                    "allow_new_risk": False,
                    "reason": "UNAVAILABLE",
                }
            )
    return sessions(f, raw, dates, c, gate)


def compare(symbol, c, dest, stage, *, joint=None):
    if stage not in ("time", "state"):
        raise ValueError(stage)
    plan = load(dest / "fit/plan.json")
    sp = load(dest / "fit/split.json")
    data.clock.require(sp, dest)
    raw = raw_for(symbol, c)
    data.clock.preflight(raw, [d for f in sp["folds"] for key in ("validation_a","validation_b") for d in f[key]])
    if data.raw_fingerprint(raw) != sp["raw_sha256"]:
        raise ValueError("Tape changed during study")
    lot = c["lot_sizes"][symbol]
    if not isinstance(lot, int) or lot < 1:
        raise ValueError("Invalid lot size")
    root = dest / stage if joint is None else joint / "replay"
    root.mkdir(exist_ok=False)
    stats = []
    days = []
    ep = []
    mtm = []
    actions = []
    transitions = []
    history = []
    lock = {}
    # If the control is the only available scale it is diagnostic even when FLAT won.
    study = plan["study"] if stage == "time" else (plan["chosen"][:1] or plan["study"][:1])
    for trial in study:
        for i, sp_i in enumerate(sp["folds"]):
            src = dest / f"fit/trial_{trial}/fold_{i}"
            m = load(src / "manifest.json")
            path = root / f"trial_{trial}/fold_{i}"
            pol = m["policy"]
            h = m["H_seconds"]
            base = reference(pol, h)
            candidates = {"unchanged": base, "flat": {"mode": "flat"}}
            peer = None
            if stage == "time":
                for name in ["wait_w", "wait_full", "after_0715", "open_only"]:
                    candidates[name] = base
                candidates["morning_short"] = {"mode": "morning_short", "h": h}
            elif joint is not None:
                # Replay the exact A lock, no extra search when Volatility arrives.
                saved = load(dest / f"state/trial_{trial}/fold_{i}/locked_on_A.json")
                if (
                    saved["forecast_sha256"] != m["A"]["sha256"]
                    or saved["dates"] != sp_i["validation_a"]
                ):
                    raise ValueError("Frozen A decision mismatch")
                lock[str(i)] = saved["winners"]
                picked = saved["winners"]["grid_A"]["kw"]
                candidates.update(
                    vol=base, grid_A=picked, vol_state=picked, wait_full=base, ready_state=picked
                )
                save(path / "locked_on_A.json", saved)
            else:
                A = stream_for(raw, sp_i["validation_a"], src, "A", m, c)
                winners, rows = choose(A, m, c, lot)
                history.extend([dict(trial=trial, fold=i, **r) for r in rows])
                lock[str(i)] = winners
                candidates.update(variants(threshold(pol, c), h, c.get("rules")))
                candidates.update({key: v["kw"] for key, v in winners.items()})
                peer_id = c["consensus_peer"].get(symbol)
                if (
                    peer_id is not None
                    and peer_id != trial
                    and (symbol == "SYN" or (pol["mode"] in ("reverse", "close_only")))
                ):
                    possible = dest / f"fit/trial_{peer_id}/fold_{i}"
                    if (possible / "manifest.json").exists():
                        peer = possible
                        candidates["consensus"] = base
                if c["gate_dir"]:
                    candidates.update(vol=base, vol_state=winners["grid_A"]["kw"])
                save(
                    path / "locked_on_A.json",
                    {
                        "source": "validation_a",
                        "dates": sp_i["validation_a"],
                        "winners": winners,
                        "fixed_variants": candidates,
                        "peer": peer_id if peer else None,
                        "forecast_sha256": m["A"]["sha256"],
                        "seed": c["seed"] + i,
                    },
                )
            print(f"{symbol} • {stage} • trial {trial} • fold {i}", flush=True)
            B = stream_for(raw, sp_i["validation_b"], src, "B", m, c, peer)
            for cost in c["costs"]:
                for name, kw in candidates.items():
                    # Stress the predeclared policies, never recalibrate under stress.
                    detail = cost == 6 or c["trace_stress"]
                    result = run(B, c, kw, name, cost, lot, detail, name in ("vol", "vol_state"))
                    idcols = {"trial": trial, "fold": i, "variant": name, "cost": cost}
                    for frame in [result.trace, result.episodes, result.fills]:
                        if len(frame):
                            frame["instrument"] = symbol
                            frame["fold_id"] = i
                            frame["cost_model_id"] = f"all_in_{cost:g}bps_rt"
                            frame["run_id"] = c["run_id"]
                            frame["policy_variant"] = name
                            frame["schema_version"] = 1
                    stats.append(dict(**idcols, **result.metrics))
                    days.append(result.days.assign(**idcols))
                    if not result.episodes.empty:
                        ep.append(result.episodes.assign(**idcols))
                    if detail:
                        mtm.append(result.mtm.assign(**idcols))
                    actions.extend(
                        [
                            dict(**idcols, action=k[0], result=k[1], reason=k[2], count=v)
                            for k, v in result.counts.items()
                        ]
                    )
                    transitions.extend(
                        [
                            dict(**idcols, before=j - 1, after=l - 1, count=result.states[j, l])
                            for j, l in np.ndindex(3, 3)
                        ]
                    )
                    write_run(result, path / f"{name}/rt_{cost:g}", detail)
    metrics = pd.DataFrame(stats)
    ds = pd.concat(days, ignore_index=True)
    episodes = pd.concat(ep, ignore_index=True) if ep else pd.DataFrame()
    mtime = pd.concat(mtm, ignore_index=True)
    if history:
        pd.DataFrame(history).to_csv(root / "calibration_A.csv", index=False)
    baseline = (
        metrics[metrics.variant.eq("unchanged")]
        .set_index(["trial", "fold", "cost"])
        .episodes.rename("ref_episodes")
    )
    metrics = metrics.join(baseline, on=["trial", "fold", "cost"])
    metrics["retention"] = metrics.episodes / metrics.ref_episodes.replace(0, np.nan)
    metrics.to_csv(root / "fold_metrics.csv", index=False)
    ds.to_csv(root / "days.csv", index=False)
    ds[ds.early_observed].groupby(["trial", "cost", "variant", "fold"], as_index=False).agg(
        covered_days=("day", "size"),
        covered_return=("daily_return", lambda x: (1 + x).prod() - 1),
        early_entry_net=("morning_net", "sum"),
    ).to_csv(root / "matched_open.csv", index=False)
    # Diagnostic subsample defined by tape coverage alone, common across every variant.
    ds[ds.cutoff_available & ~ds.missing].groupby(
        ["trial", "cost", "variant", "fold"], as_index=False
    ).agg(
        observed_cutoffs=("day", "size"),
        compounded_on_covered_days=("daily_return", lambda x: (1 + x).prod() - 1),
        executed_fills=("fills", "sum"),
        closed_episodes=("episodes", "sum"),
    ).to_csv(root / "matched_cutoff.csv", index=False)
    pd.DataFrame(actions).to_csv(root / "actions.csv", index=False)
    pd.DataFrame(transitions).to_csv(root / "position_transitions.csv", index=False)
    mtime.to_csv(root / "mtm_by_time.csv", index=False)
    if not episodes.empty:
        closed = episodes[episodes.closed].copy()
        closed["win"] = closed.net > 0
        for cols, filename in [
            (["time_bin", "side"], "time_of_day"),
            (["regime_id", "side"], "by_regime"),
        ]:
            closed.groupby(["trial", "variant", "cost", "fold", *cols], as_index=False).agg(
                n=("net", "size"),
                net=("net", "sum"),
                fees=("fees", "sum"),
                mean_duration=("duration_sec", "mean"),
                median_duration=("duration_sec", "median"),
                win_rate=("win", "mean"),
                mean_mu=("mu_bps", "mean"),
                ready_share=("ready", "mean"),
                avg_history=("history_trades", "mean"),
            ).to_csv(root / f"{filename}.csv", index=False)
        episodes.to_csv(root / "all_episodes.csv", index=False)
        marked = episodes.groupby(
            ["trial", "variant", "cost", "fold", "time_bin", "closed"], as_index=False
        ).net.sum()
        marked.to_csv(root / "entry_pnl_with_marks.csv", index=False)
    else:
        pd.DataFrame(columns=["trial", "variant", "cost", "fold", "time_bin", "side", "net"]).to_csv(
            root / "time_of_day.csv", index=False
        )
    pairs = [(k, "unchanged") for k in metrics.variant.unique() if k not in ("unchanged", "flat")]
    pairs += [
        ("tpe_A", "stratified_A"),
        ("grid_A", "state"),
        ("vol_state", "grid_A"),
        ("vol_state", "vol"),
        ("vol", "wait_full"),
        ("vol_state", "ready_state"),
    ]
    paired_days(ds, pairs, c).to_csv(root / "paired_bootstrap.csv", index=False)
    overview = metrics.groupby(["trial", "cost", "variant"], as_index=False).agg(
        compounded=("total_return", lambda x: (1 + x).prod() - 1),
        worst=("total_return", "min"),
        wins=("total_return", lambda x: (x > 0).sum()),
        folds=("fold", "size"),
        worst_dd=("drawdown", "min"),
        episodes=("episodes", "sum"),
        fills=("fills", "sum"),
        fees=("fees", "sum"),
        turnover=("turnover", "sum"),
        unresolved=("unresolved_days", "sum"),
        missing=("missing_days", "sum"),
    )
    if not episodes.empty:
        agg = closed.groupby(["trial", "cost", "variant"]).agg(
            win_rate=("win", "mean"),
            net_per_episode=("net", "mean"),
            pf=("net", lambda x: x[x > 0].sum() / (-x[x < 0].sum()) if (x < 0).any() else np.nan),
        )
        overview = overview.join(agg, on=["trial", "cost", "variant"])
    overview["includes_unresolved_marks"] = overview.unresolved.gt(0)
    overview["independent"] = False
    overview.to_csv(root / "comparison.csv", index=False)
    for trial in study:
        for name in ["unchanged"] if stage == "time" else ["grid_A"]:

            def mask(frame, trial=trial, name=name):
                return frame.trial.eq(trial) & frame.cost.eq(6) & frame.variant.eq(name)

            subset = episodes[mask(episodes)] if not episodes.empty else episodes
            folder = root / f"trial_{trial}"
            plots(
                folder,
                subset,
                ds[mask(ds)],
                f"{symbol} {trial} / {name} incl. marks",
                mtime[mask(mtime)],
            )
            dependencies(
                subset[subset.closed] if len(subset) else subset, folder, c["min_dependency_days"]
            )
    fig, ax = plt.subplots(figsize=(9, 5))
    data6 = overview[overview.cost.eq(6)].pivot(index="variant", columns="trial", values="compounded")
    (100 * data6).plot.barh(ax=ax, grid=True)
    ax.set(
        title=symbol + " / " + stage + " • development • 6 bps",
        xlabel="Compounded return (%)",
        ylabel="",
    )
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)
    save(
        root / "manifest.json",
        {
            "run_id": c["run_id"],
            "symbol": symbol,
            "raw_hash": sp["raw_sha256"],
            "through": c["development_end"],
            "scope": "diagnostic B; no auto-promotion",
            "timing": "next strictly later tick within 5s",
            "costs": c["costs"],
            "cutoff": c["cutoff_msk"],
            "session_contract": data.clock.contract(),
            "cutoff_missing": "exit plan required, at21 uses penultimate on short tapes",
            "locked_on_A": lock,
            "synthetic": symbol == "SYN",
        },
    )
    return overview
