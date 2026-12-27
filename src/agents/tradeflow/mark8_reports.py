"""Descriptive evidence only. Ranking uses development blocks, no prospective data."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .mark8_rank import OLD, ROOT, legacy, load, output, published, rank, save

GREEN = "#007a68"
BLUE = "#2166ad"
RED = "#bb443e"
ZONE = "Europe/Moscow"
BINS = ["before_07", "07:00-07:15", "07:15-10:00", "10:00-14:00", "14:00-18:40", "18:40-cutoff"]
EDGES = [420, 435, 600, 840, 1120]


def slots(minutes):
    return np.array(BINS)[np.searchsorted(EDGES, minutes, side="right")]


def figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def describe_time(df):
    return df.groupby(["fold", "time_bin", "side"], as_index=False).agg(
        episodes=("net", "size"),
        net=("net", "sum"),
        win_rate=("net", lambda x: (x > 0).mean()),
        median_sec=("duration_sec", "median"),
        mean_sec=("duration_sec", "mean"),
    )


def plots(folder, e, d, title, mtm=None):
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.r_[0, 100 * ((1 + d.daily_return).cumprod() - 1)]
    x = np.arange(len(y))
    ax.plot(x, y, "o-", color=BLUE, ms=3)
    ax.axhline(0, color="gray", lw=0.8)
    for k in np.flatnonzero(d.fold.diff().fillna(0)):
        ax.axvline(k, color="gray", ls="--", lw=0.8)
    locs = np.unique(np.linspace(1, len(d), min(len(d), 9)).astype(int))
    ax.set_xticks(locs, [str(d.iloc[j - 1].day)[5:] for j in locs])
    ax.set(title=title + "  |  linked daily returns", ylabel="Return, %", xlabel="Session (MM-DD)")
    figure(fig, folder / "equity.png")
    if e.empty:
        return
    b = e.groupby("time_bin").net.sum().reindex(BINS, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(b))
    ax.barh(x - 0.18, b / 1000, 0.36, color=BLUE, label="Episode entry")
    if mtm is not None:
        a = mtm.groupby("time_bin").mtm_net.sum().reindex(BINS, fill_value=0)
        ax.barh(x + 0.18, a / 1000, 0.36, color=GREEN, label="Mark-to-market")
    ax.set_yticks(x, BINS)
    ax.invert_yaxis()
    ax.set(title=title + "  |  PnL attribution (MSK)", xlabel="Net PnL, thousand RUB")
    ax.axvline(0, color="gray", lw=0.7)
    ax.legend()
    figure(fig, folder / "time_of_day.png")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for side, color in [("long", GREEN), ("short", BLUE)]:
        v = e.loc[e.side == side, "duration_sec"].sort_values() / 60
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(v), color=color, label=side)
    ax.set(title=title + "  |  duration distribution", xlabel="Minutes held", ylabel="Cumulative share")
    ax.legend()
    figure(fig, folder / "durations.png")


def dependencies(e, folder, minimum):
    if e.empty:
        return
    z = e.sort_values(["fold", "day", "entry_ts_ns"]).copy()
    z["outcome"] = np.select([z.net > 0, z.net < 0], ["win", "loss"], default="zero")
    z["prior"] = z.groupby(["fold", "day"]).outcome.shift()
    x = z.dropna(subset=["prior"])
    counts = pd.crosstab(x.prior, x.outcome).reindex(
        index=["loss", "win", "zero"], columns=["loss", "win", "zero"], fill_value=0
    )
    counts.to_csv(folder / "transition_counts.csv")
    probs = counts.div(counts.sum(1).replace(0, np.nan), axis=0)
    probs.to_csv(folder / "transition_matrix.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.imshow(probs, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(3, 3):
        v = probs.iloc[i, j]
        ax.text(
            j,
            i,
            "n/a" if pd.isna(v) else f"{v:.0%}  ({counts.iloc[i, j]})",
            ha="center",
            va="center",
            color="white" if v > 0.58 else "black",
        )
    ax.set_xticks(range(3), counts.columns)
    ax.set_yticks(range(3), counts.index)
    ax.set(title="Within-session transitions", xlabel="Next episode", ylabel="Prior episode")
    figure(fig, folder / "transition_matrix.png")
    d = x.groupby(["prior", "day"]).net.agg(["mean", "size"]).reset_index()
    h = (
        d.groupby("prior")
        .agg(days=("day", "size"), n=("size", "sum"), day_balanced_pnl=("mean", "mean"))
        .reset_index()
    )
    h["sufficient_days"] = h.days >= minimum
    h.loc[~h.sufficient_days, "day_balanced_pnl"] = np.nan
    h.to_csv(folder / "after_outcome.csv", index=False)


def observed_141(p, folder, c):
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    daily = []
    for i, sp in enumerate(load(p / "selection.json")["folds"]):
        ep = p / f"best_fold{i}_episodes.csv"
        if not ep.exists() or not (p / f"best_fold{i}_fills.csv").exists():
            return
        x = pd.read_csv(p / f"best_fold{i}_fills.csv")
        e = pd.read_csv(ep)
        e["fold"] = i
        t = pd.to_datetime(e.entry_ts, utc=True).dt.tz_convert(ZONE)
        e["entry_ts_ns"] = t.astype("int64")
        e["time_bin"] = slots(t.dt.hour * 60 + t.dt.minute)
        fees = (x.price * x.delta).abs() * 0.0003
        change = x.qty_before * x.price.diff().fillna(0) - fees
        np.testing.assert_allclose(1e6 + change.cumsum(), x.equity, rtol=0, atol=0.01)
        np.testing.assert_allclose(change.sum(), e.net.sum(), atol=0.01)

        days = pd.Index(sp["validation_b"], name="day")
        end = x.groupby("day").equity.last().reindex(days).ffill().fillna(1e6)
        df = pd.DataFrame(
            {
                "fold": i,
                "daily_return": end / end.shift(fill_value=1e6) - 1,
                "first_side": e.groupby("day").side.first(),
                "first_entry_msk": t.groupby(e.day).first(),
                "fills": x.groupby("day").size().reindex(days, fill_value=0),
                "early_net": e[e.time_bin == BINS[1]]
                .groupby("day")
                .net.sum()
                .reindex(days, fill_value=0),
                "net": change.groupby(x.day).sum().reindex(days, fill_value=0),
            }
        )
        diag = p / f"best_fold{i}_cutoff_diagnostics.csv"
        if diag.exists():
            coverage = pd.read_csv(diag).set_index("day").reindex(days)
            df["observed_close_msk"] = pd.to_datetime(coverage.close_ts, utc=True).dt.tz_convert(ZONE)
            df["delay_sec"] = coverage.delay_sec
            df["cutoff_tick_5s"] = coverage.delay_sec.between(0, 5)
            df["legacy_last_reason"] = x.groupby("day").reason.last()
            df["legacy_early_day_end"] = df.legacy_last_reason.eq("day_end") & coverage.delay_sec.lt(0)
        daily.append(df.reset_index())
        records.append(e)
    e = pd.concat(records, ignore_index=True)
    d = pd.concat(daily, ignore_index=True)
    describe_time(e).to_csv(folder / "time_of_day.csv", index=False)
    d.to_csv(folder / "days.csv", index=False)
    first = e.time_bin.eq(BINS[1])
    save(
        folder / "audit.json",
        {
            "scope": "historical trial 141; no counterfactual or tick MTM without tape",
            "days": len(d),
            "first_short": (d.first_side == "short").sum(),
            "cutoff_tick_5s_days": d.cutoff_tick_5s.sum() if "cutoff_tick_5s" in d else None,
            "legacy_early_day_end_days": d.legacy_early_day_end.sum()
            if "legacy_early_day_end" in d
            else None,
            "early_net": e.net[first].sum(),
            "other_net": e.net[~first].sum(),
            "early_median_sec": e.duration_sec[first].median(),
            "per_fold_early": e[first].groupby("fold").net.sum().to_dict(),
            "total_fills": d.fills.sum(),
            "episodes": len(e),
        },
    )
    plots(folder, e, d, "GAZP 141 / Mark 7 development")
    dependencies(e, folder, c["min_dependency_days"])


def historical(symbol, c, d):
    d.mkdir(parents=True, exist_ok=True)
    from src.tradeflow import session_clock as clock
    from src.tradeflow import research_setup as setup
    old = setup.folder6(ROOT,symbol)
    if (old / "scale_trials.csv").exists() and (old / "manifest.json").exists() and load(old / "manifest.json").get("selected_trial") is not None:
        try:
            short = legacy(symbol, c)
        except FileNotFoundError as e:
            # Mark 8 повторяет прогнозы Mark 7. Исторический обзор 6.4 необязателен.
            save(d/"legacy_unavailable.json",{"reason":str(e)})
            short = None
        if short is not None: short.to_csv(d / "legacy_shortlist.csv", index=False)
        history = old / "metrics.csv"
        if history.exists():
            z = pd.read_csv(history)
            z = z[(z.configuration == "best") & z.cost.isin(c["costs"])]
            z[
                [
                    "trial",
                    "window",
                    "h",
                    "period",
                    "cost",
                    "mode",
                    "total_return",
                    "fees",
                    "drawdown",
                    "episodes",
                    "fills",
                    "win_rate",
                ]
            ].assign(history_run=load(old / "manifest.json")["run_id"], independent=False).to_csv(
                d / "mark64_history.csv", index=False
            )
    src = published(symbol, c)
    if src is None:
        save(
            d / "selected_strategy.json",
            {"scope": "No comparable WF results", "champion": None, "challenger": None, "live": False},
        )
        return None
    p, info, f = src
    ref = c["reference_trial"].get(symbol, info["best_active"]["trial"])
    t = rank(f, c, ref)
    ids = output(t, d, symbol + " / Mark 7 development")
    f.to_csv(d / "fold_metrics.csv", index=False)
    save(
        d / "selected_strategy.json",
        {
            "scope": "offline / development only",
            "reference_trial": ref,
            "source_run": info["run_id"],
            "through": info["development_last_day"],
            "raw_hash": info["development_raw_hash"],
            "champion": ids[0] if ids else "FLAT",
            "challenger": ids[1] if len(ids) > 1 else None,
            "folds": info["folds"],
            "live": False,
            "weights_exported": False,
            "policies": [
                {
                    "trial": r.trial,
                    "fold": r.fold,
                    "window": r.window,
                    "horizon": r.horizon,
                    "variant": r.variant,
                    "policy": json.loads(r.policy),
                }
                for r in f[f.trial.isin(ids)].itertuples()
            ],
        },
    )
    # Hold the variant fixed across W/H to show sensitivity to prior SL/TP selection.
    all_rows = pd.read_csv(p / "folds.csv")
    same = {}
    for variant in ["base", "sl_tp"]:
        variant_rows = all_rows[all_rows.variant.eq(variant)].merge(
            f[["trial", "fold", "window", "horizon", "days", variant + "_score"]],
            on=["trial", "fold"],
            validate="one_to_one",
        )
        variant_rows["old_score"] = variant_rows[variant + "_score"]
        if not variant_rows.empty:
            comparison = rank(variant_rows, c, ref)
            comparison.to_csv(d / f"rank_{variant}_only.csv", index=False)
            same[variant] = comparison.set_index("trial")[
                ["compound", "positive", "episodes", "worst_abs_dd", "eligible"]
            ]
    if len(same) == 2:
        paired = same["base"].add_prefix("base_").join(same["sl_tp"].add_prefix("sl_tp_"), how="inner")
        delta = paired.sl_tp_compound - paired.base_compound
        paired["sl_tp_minus_base_pp"] = 100 * delta
        paired.to_csv(d / "paired_barriers.csv")
        save(
            d / "paired_barriers.json",
            {
                "pairs": len(paired),
                "improved": (delta > 1e-10).sum(),
                "worsened": (delta < -1e-10).sum(),
                "equal": (delta.abs() <= 1e-10).sum(),
                "median_change_pp": 100 * delta.median(),
                "subset": "unique complete W/H, before new eligibility filters",
                "independent": False,
            },
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        x, y = paired.base_compound * 100, paired.sl_tp_compound * 100
        limits = [min(x.min(), y.min()) - 3, max(x.max(), y.max()) + 3]
        ax.plot(limits, limits, ls="--", color="grey", lw=0.8)
        ax.scatter(x, y, c=np.where(delta > 1e-10, GREEN, np.where(delta < -1e-10, RED, BLUE)), s=21)
        for i in [ref]:
            if i in x.index:
                ax.annotate(str(i), (x[i], y[i]), xytext=(-10, 8), textcoords="offset points")
        ax.set(
            xlim=limits,
            ylim=limits,
            xlabel="Base (%)",
            ylabel="SL/TP selected on A (%)",
            title=symbol + " / same W,H • paired development returns",
        )
        figure(fig, d / "paired_barriers.png")
    # Sensitivity to dropping a development block. The published shortlist already saw B.
    if f.fold.nunique() >= 3:
        drops = []
        for i in sorted(f.fold.unique()):
            alt = rank(f[f.fold != i], c, ref)
            drops.append(alt[["trial", "new_rank", "eligible"]].assign(omitted_B=i))
        pd.concat(drops).to_csv(d / "rank_sensitivity.csv", index=False)
    return t
