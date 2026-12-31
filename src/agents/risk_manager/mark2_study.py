"""Сравнение на заранее выделенных блоках. Подбор получает только A."""

from pathlib import Path
from dataclasses import replace, asdict
import json
import numpy as np
import pandas as pd
from .mark2_target import Rule
from .mark2_sources import check, load_blocks, audit_archives
from .mark2_replay import sessions, replay, mark8_reference


def grid(c, stage):
    g = c["grid"]

    def rule(kind, **values):
        return Rule(
            kind=kind,
            entry_budget=c["entry_budget"],
            guard_s=g["guard_s"],
            epsilon=g["epsilon"],
            bmax=g["maxband"],
            clock_s=g["clock_s"],
            strength=g["strength"],
            friction=g["friction"],
            **values,
        )

    methods = {"H1": [rule("H1")]}
    if stage in (1, 4):
        for name in ("sign", "mark8"):
            methods[name] = [rule(name)]
    if stage in (2, 4):
        methods["H2_fixed"] = [rule("H2", band=v) for v in g["bands"]]
        b = tuple(g["coeff"])
        # Убираем по одному коэффициенту при добавлении, тестируем оба знака b3 и b4.
        coeffs = [b[:n] + (0.0,) * (5 - n) for n in range(1, 6)]
        coeffs.extend([(*b[:3], -b[3], 0.0), (*b[:4], -b[4])])
        methods["H2"] = [rule("H2", coeff=v) for v in coeffs]
        methods["H2_edge"] = [replace(v, edge=True) for v in methods["H2"]]
        methods["H3"] = [rule("H3", step=v) for v in g["steps"]]
        methods["H3_dynamic"] = [rule("H3", step=g["dynamic_step"], dynamic=True)]
        methods["H3_fast"] = [rule("H3", fast_reduce=True, step=g["dynamic_step"])]
        methods["H3_zero"] = [rule("H3", via_zero=True, step=g["dynamic_step"])]
        if g["combo"]:
            methods["H23"] = [
                rule("H23", band=v, step=t) for v in g["bands"] for t in g["steps"]
            ]
    if stage in (3, 4):
        methods["H4"] = [rule("H4", gamma=v) for v in g["gammas"]]
    return methods


def score(a, h1, min_days):
    check(a.day.tolist() == h1.day.tolist(), "разные наборы дней в A")
    if len(a) < max(2, min_days):
        return None
    diff = np.log1p(a.r.to_numpy()) - np.log1p(h1.r.to_numpy())
    return float(np.sort(diff)[:-1].mean())


def encode(x):
    return json.dumps(
        x,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        default=lambda v: v.item(),
    )


def fit_a(block, train, c, stage, filtered):
    check(
        [s.day for s in train] == block.a and max(block.a) < min(block.b),
        "калибровка только на A",
    )
    opts = grid(c, stage)
    evidence = []
    picks = {}
    cache = {}
    cost = c["selection_cost"]

    def run(rule):
        if rule not in cache:
            cache[rule] = replay(block, train, c, rule, cost, filtered)
        return cache[rule]

    baseline = run(opts["H1"][0])
    h1 = baseline.daily
    enough = len(train) >= max(2, c["min_days"])

    def assess(family, index, r):
        a = run(r)
        days = a.daily
        value = score(days, h1, c["min_days"])
        evidence.append(
            dict(
                fold=block.index,
                filtered=filtered,
                method=family,
                trial=index,
                parameters=encode(asdict(r)),
                score=value,
                days=len(train),
                through=max(block.a),
                first_B=min(block.b),
                return_A=float((1 + days.r).prod() - 1),
                fees_A=days.fees.sum(),
                intraday_dd_A=days.intraday_dd.min(),
                fills_A=int(days.fills.sum()),
                time_A=days.seconds_exposed.sum(),
                positions_A=int(days.positions.sum()),
                turnover_A=days.turnover.sum(),
                selection_cost=cost,
                search_allowed=enough,
            )
        )
        return value

    for family, rules in opts.items():
        best = None
        for n, r in enumerate(rules if enough else rules[:1]):
            val = assess(family, n, r)
            if best is None or val > best:
                best = val
                picks[family] = r
    if enough and c["optuna_trials"]:
        import optuna

        for family in ("H2", "H3", "H4"):
            if family not in opts:
                continue
            base = opts[family][0]
            rules = []

            def objective(t):
                if family == "H2":
                    r = replace(
                        base,
                        coeff=tuple(
                            t.suggest_float(f"b{i}", *bounds)
                            for i, bounds in enumerate(c["bounds"]["H2"])
                        ),
                    )
                elif family == "H3":
                    r = replace(base, step=t.suggest_float("step", *c["bounds"]["H3"]))
                else:
                    r = replace(
                        base,
                        gamma=t.suggest_float("gamma", *c["bounds"]["H4"], log=True),
                    )
                rules.append(r)
                return assess(family + "_optuna", t.number, r)

            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=c["seed"])
            )
            study.optimize(objective, n_trials=c["optuna_trials"])
            picks[family + "_optuna"] = rules[study.best_trial.number]
    # При равенстве на A используется первый заданный вариант, без просмотра B.
    if enough and stage == 4 and c["match_steps"] > 0:
        controls = [
            replace(picks["mark8"], scale=float(s))
            for s in np.linspace(0, 1, c["match_steps"] + 1)
        ]
        risk = [float(run(r).daily.r.std(ddof=1)) for r in controls]
        for name in ("H1", "H2", "H3", "H4"):
            target = float(run(picks[name]).daily.r.std(ddof=1))
            i = int(np.argmin(np.abs(np.array(risk) - target)))
            picks["matched_" + name] = controls[i]
            assess("matched_" + name, i, controls[i])
            evidence[-1].update(target_std_A=target, matched_std_A=risk[i])
    return picks, evidence


def summarize_day(d, eps):
    eq = np.r_[1.0, (1 + d.r.to_numpy()).cumprod()]
    x = eps.net_pnl if len(eps) else pd.Series(dtype=float)
    return dict(
        days=len(d),
        total_return=float(eq[-1] - 1),
        daily_dd=float((eq / np.maximum.accumulate(eq) - 1).min()),
        intraday_dd=float(d.intraday_dd.min()),
        mean_trade=x.mean(),
        avg_win=x[x > 0].mean(),
        avg_loss=x[x < 0].mean(),
        win_rate=(x > 0).mean() if len(x) else np.nan,
        turnover=d.turnover.sum(),
        fees=d.fees.sum(),
        funding=d.funding.sum(),
        fills=int(d.fills.sum()),
        positions=len(x),
        days_zero=int(d.fills.eq(0).sum()),
        peak_x=d.peak_x.max(),
        std_daily=d.r.std(),
        seconds_exposed=d.seconds_exposed.sum(),
        mean_exposure=d.mean_exposure.mean(),
        tracking=d.tracking.sum() / max(1, d.targets.sum()),
        net_rub_sum=d.net.sum(),
        fractional=int(d.fractional.sum()),
        targets=int(d.targets.sum()),
        same_side=int(d.adjustments.sum()),
        changes=int(d.changes.sum()),
        max_cash_error=d.reconciliation.abs().max(),
        worst_fold=d.groupby("fold").r.apply(lambda r: (1 + r).prod() - 1).min(),
    )


def paired_interval(df, draws, length, seed):
    """Блоки соседних дат выбираются в пределах своего fold, без переноса через границу."""
    rnd = np.random.default_rng(seed)
    sums = np.zeros(draws)
    for _, g in df.sort_values("day").groupby("fold"):
        x = g.delta.to_numpy()
        n = len(x)
        k = min(n, length)
        starts = rnd.integers(0, n - k + 1, size=(draws, (n + k - 1) // k))
        ix = (starts[:, :, None] + np.arange(k)).reshape(draws, -1)[:, :n]
        sums += x[ix].sum(axis=1)
    return np.quantile(sums / len(df), [0.025, 0.975])


def save_table(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, compression="zstd", index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")


def save_result(x, folder):
    for frame, file in [
        (x.decisions, "decisions.parquet"),
        (x.fills, "fills.parquet"),
        (x.orders, "orders.parquet"),
        (x.episodes, "episodes.parquet"),
        (x.exposure, "reconciliation.csv"),
        (x.daily, "daily.csv"),
    ]:
        save_table(frame, folder / file)


def skip_effects(x, block, stream, c, r, cost, filtered):
    d = x.decisions
    if d.empty:
        return []
    affected = d[(d.reason == "band") & d.filled_lots.ne(d.desired_lots)]
    out = []
    for row in affected.itertuples():
        alt = replay(block, stream, c, r, cost, filtered, skip_override=row.event_id)
        effect = alt.daily.net.sum() - x.daily.net.sum()
        changed = bool(len(alt.fills) and alt.fills.event_id.eq(row.event_id).any())
        out.append(
            dict(
                day=row.day,
                event_id=row.event_id,
                changed=changed,
                missed_net=effect,
                classification="unfilled"
                if not changed
                else "profit"
                if effect > 0.005
                else "loss"
                if effect < -0.005
                else "flat",
            )
        )
    return out


def distribution(trace):
    d = trace.copy()
    d["value"] = d.base_target_weight.map(
        lambda v: "hold" if pd.isna(v) else f"{float(v):.8g}"
    )
    return (
        d.groupby(["action", "value", "result"], dropna=False)
        .size()
        .reset_index(name="events")
    )


def reference_audit(root, block, c, dest):
    evidence = []
    for filt in (False, True):
        s = mark8_reference(block, c, c["selection_cost"], filt)
        path = dest / f"native_{int(filt)}"
        save_table(distribution(s.trace), path / "intents.csv")
        save_table(s.fills, path / "fills.csv")
        save_table(s.days, path / "daily.csv")
        save_table(s.trace, path / "trace.parquet")
        u = s.trace.base_target_weight.dropna()
        matched = None
        if c["source"] != "synthetic" and not filt:
            old = (
                Path(root)
                / "research/tradeflow/mark_8/outputs"
                / block.run
                / block.symbol
                / "state"
                / f"trial_{c['trial']}"
                / f"fold_{block.index}"
                / "unchanged"
                / f"rt_{c['selection_cost']}"
                / "fills.csv"
            )
            if old.exists() and old.stat().st_size > 5:
                ref = pd.read_csv(old)
                cols = ["event_id", "filled_ts_ns", "delta_lots", "price"]
                pd.testing.assert_frame_equal(
                    ref[cols].reset_index(drop=True),
                    s.fills[cols].reset_index(drop=True),
                    check_dtype=False,
                    check_exact=True,
                )
                matched = True
        evidence.append(
            dict(
                fold=block.index,
                filtered=filt,
                archive_match=matched,
                actions=len(s.trace),
                fills=len(s.fills),
                targets=len(u),
                fractional=int(((u.abs() > 0) & (u.abs() < 1)).sum()),
                total_return=s.metrics["total_return"],
                fees=s.metrics["fees"],
            )
        )
    return evidence


def experiment(root, c, stage, block, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    ref = reference_audit(root, block, c, dest)
    save_table(pd.DataFrame(ref), dest / "native.csv")
    save_table(block.scores, dest / "inputs.parquet")
    (dest / "provenance.json").write_text(
        encode(
            dict(
                source=c["source"],
                ticker=block.symbol,
                run=block.run,
                model=block.model,
                fold=block.index,
                A=block.a,
                B=block.b,
                policy=block.policy,
                proof=block.evidence,
            )
        ),
        encoding="utf-8",
    )
    a = sessions(block, "A", c)
    params = []
    runs = []
    folds = []
    episodes = []
    skips = []
    locks = {}
    for filt in [False, True]:
        picks, values = fit_a(block, a, c, stage, filt)
        params.extend(values)
        locks[filt] = picks
    (dest / "locked_A.json").write_text(
        encode(
            {
                str(int(key)): {k: asdict(v) for k, v in picks.items()}
                for key, picks in locks.items()
            }
        ),
        encoding="utf-8",
    )
    save_table(pd.DataFrame(params), dest / "selection_A.csv")
    b = sessions(block, "B", c)
    for filt, picks in locks.items():
        for cost in c["costs"]:
            cache = {}
            for name, r in picks.items():
                tags = dict(method=name, cost=cost, filtered=filt)
                path = dest / f"gate_{int(filt)}" / f"rt_{cost}" / name
                if r in cache:
                    result, source = cache[r]
                    path.mkdir(parents=True, exist_ok=True)
                    (path / "same_as.txt").write_text("../" + source, encoding="utf-8")
                else:
                    result = replay(block, b, c, r, cost, filt, detail=True)
                    save_result(result, path)
                    cache[r] = result, name
                if (
                    r.kind in ("H2", "H23")
                    and c["counterfactual"]
                    and (cost == c["selection_cost"] or c["skip_all_costs"])
                ):
                    for row in skip_effects(result, block, b, c, r, cost, filt):
                        skips.append(row | tags | dict(fold=block.index))
                runs.append(result.daily.assign(**tags))
                if len(result.episodes):
                    episodes.append(result.episodes.assign(**tags, fold=block.index))
                folds.append(
                    dict(
                        fold=block.index,
                        rule=encode(asdict(r)),
                        **tags,
                        **summarize_day(result.daily, result.episodes),
                    )
                )
    save_table(pd.concat(runs, ignore_index=True), dest / "days.csv")
    save_table(pd.DataFrame(folds), dest / "folds.csv")
    save_table(
        pd.concat(episodes, ignore_index=True)
        if episodes
        else pd.DataFrame(columns=["method", "filtered", "cost", "fold", "net_pnl"]),
        dest / "all_episodes.csv",
    )
    save_table(
        pd.DataFrame(
            skips,
            columns="fold method filtered cost day event_id changed missed_net classification".split(),
        ),
        dest / "skips.csv",
    )
    print(
        f"Блок {block.index} • A {len(block.a)} дн. • B {len(block.b)} дн. • {len(folds)} сравнений",
        flush=True,
    )


def report(folder, c):
    import matplotlib.pyplot as plt

    def read(name):
        return pd.concat(
            [pd.read_csv(folder / str(i) / (name + ".csv")) for i in c["folds"]],
            ignore_index=True,
        )

    days = read("days")
    eps = read("all_episodes")
    skips = read("skips")
    results = []
    pairs = []
    for (gate, cost), part in days.groupby(["filtered", "cost"]):
        base = part[part.method == "H1"].sort_values("day")
        for method, d in part.groupby("method"):
            d = d.sort_values("day").copy()
            check(d.day.tolist() == base.day.tolist(), "даты")
            d["delta"] = np.log1p(d.r) - np.log1p(base.r.values)
            pairs.append(d)
            lo, hi = paired_interval(
                d, c["bootstrap_draws"], c["block_length"], c["seed"]
            )
            e = eps[
                (eps.method == method) & (eps.filtered == gate) & (eps.cost == cost)
            ]
            s = skips[
                (skips.method == method)
                & (skips.filtered == gate)
                & (skips.cost == cost)
            ]
            results.append(
                dict(
                    method=method,
                    cost=cost,
                    filtered=gate,
                    delta_log=d.delta.mean(),
                    low=lo,
                    high=hi,
                    saved_fees=base.fees.sum() - d.fees.sum(),
                    missed_net_path=base.net.sum() - d.net.sum(),
                    skipped_wins=(s.classification == "profit").sum()
                    if len(s)
                    else None,
                    skipped_losses=(s.classification == "loss").sum()
                    if len(s)
                    else None,
                    **summarize_day(d, e),
                )
            )
    summary = pd.DataFrame(results)
    save_table(summary, folder / "summary.csv")
    save_table(pd.concat(pairs), folder / "paired.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for j, g in enumerate([False, True]):
        a = days[(days.filtered == g) & (days.cost == c["selection_cost"])]
        for key in ["sign", "mark8", "H1", "H2", "H3", "H4"]:
            x = a[a.method == key].sort_values("day")
            if x.empty:
                continue
            y = np.r_[1.0, (1 + x.r.values).cumprod()]
            axes[0, j].plot((y - 1) * 100, label=key)
            axes[1, j].plot((y / np.maximum.accumulate(y) - 1) * 100)
        axes[0, j].set_title("С фильтром" if g else "Без фильтра")
        axes[0, j].legend(ncol=3, fontsize=8)
        axes[1, j].set_xlabel("День B")
    axes[0, 0].set_ylabel("Доходность, %")
    axes[1, 0].set_ylabel("Просадка по дням, %")
    for ax in axes.flat:
        ax.grid(alpha=0.22)
    fig.suptitle(
        f"{c['ticker']} • {c['selection_cost']} б.п. • "
        + (
            "Искусственные данные"
            if c["source"] == "synthetic"
            else "Исследовательская история"
        )
    )
    fig.tight_layout()
    fig.savefig(folder / "equity.png", dpi=145)
    plt.close(fig)
    return summary


def run(root, c, stage):
    from datetime import datetime

    root = Path(root)
    dest = (
        root
        / "research/risk_manager/mark_2/results"
        / (c["ticker"] + f"_{stage}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    dest.mkdir(parents=True)
    save_table(audit_archives(root), dest / "archive_actions.csv")
    for block in load_blocks(root, c):
        experiment(root, c, stage, block, dest / str(block.index))
    return dest, report(dest, c)
