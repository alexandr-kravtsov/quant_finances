"""Only development observations. Missing turnover stays unknown."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / "research/tradeflow/mark_8"
OLD = HOME.parent / "mark_6/outputs/mark_6_4"
WF = HOME.parent / "mark_7/outputs"


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def load(p):
    return json.loads(read(p))


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        ),
        encoding="utf-8",
    )


def order(g, baseline, c):
    ret = g.b_return.to_numpy(float)
    obs = g.days.to_numpy(float)
    valid = np.isfinite(ret).all() and (ret > -1).all() and (obs > 0).all()
    z = np.log1p(ret) / obs if valid else np.full(len(g), -np.inf)
    dd = g.b_drawdown.abs().max()
    retention = g.set_index("fold").b_episodes.div(baseline.replace(0, np.nan))
    reasons = []
    if not valid:
        reasons.append("invalid")
    for key, col in [
        ("min_days", "b_traded_days"),
        ("min_fills", "b_fills"),
        ("min_episodes", "b_episodes"),
    ]:
        if not g[col].ge(c[key]).all():
            reasons.append(key)
    if not g.b_drawdown.abs().le(c["max_dd"]).all():
        reasons.append("dd")
    if c["min_retention"] and not retention.dropna().ge(c["min_retention"]).all():
        reasons.append("retention")
    if not valid or sum(np.log1p(ret)) <= 0:
        reasons.append("flat_preferred")
    return {
        "positive": (ret > 0).sum(),
        "fraction": (ret > 0).mean(),
        "min_daily_log": z.min(),
        "median_daily_log": np.median(z),
        "worst_return": ret.min(),
        "compound": np.prod(1 + ret) - 1,
        "worst_abs_dd": dd,
        "episodes": g.b_episodes.sum(),
        "min_retention": retention.min(),
        "turnover": g.b_turnover.sum(skipna=False) if "b_turnover" in g else np.nan,
        "eligible": not reasons,
        "reject": ",".join(reasons),
    }


def rank(f, c, ref):
    if f.empty:
        return pd.DataFrame()
    b = f[f.trial.eq(ref)].set_index("fold").b_episodes
    if b.empty or b.index.has_duplicates:
        raise ValueError("Missing or ambiguous reference")
    out = []
    for i, g in f.groupby("trial"):
        if sorted(g.fold) != sorted(b.index) or g[["window", "horizon"]].drop_duplicates().shape[0] != 1:
            raise ValueError("Missing fold")
        a = g.iloc[0]
        out.append(
            dict(
                trial=i,
                window=a.window,
                horizon=a.horizon,
                variant=a.variant,
                old_score=a.old_score,
                **order(g, b, c),
                **{f"B{r.fold}": r.b_return for r in g.itertuples()},
            )
        )
    t = pd.DataFrame(out)
    t["old_rank"] = t.old_score.rank(method="min", ascending=False)
    cols = ["fraction", "min_daily_log", "median_daily_log", "worst_abs_dd"]
    signs = [1, 1, 1, -1]
    if t.turnover.notna().all():
        cols += ["turnover"]
        signs += [-1]
    x = t[cols].values * signs
    ok = t.eligible.to_numpy()
    t["pareto"] = [ok[i] and not (ok & (x >= v).all(1) & (x > v).any(1)).any() for i, v in enumerate(x)]
    for i, r in t.iterrows():
        near = t[
            ((t.window - r.window).abs() <= 100)
            & ((t.horizon - r.horizon).abs() <= 60)
            & (t.trial != r.trial)
        ]
        t.loc[i, ["neighbors", "all_green_neighbors"]] = [len(near), int(near.fraction.eq(1).sum())]
    t = t.sort_values(
        ["eligible"] + cols + ["trial"], ascending=[False] + [s < 0 for s in signs] + [True]
    ).reset_index(drop=True)
    t["new_rank"] = t.eligible.cumsum().where(t.eligible).astype("Int64")
    return t


def source(symbol, c):
    parent = WF / symbol / "01_walkforward"
    if symbol in c["wf_runs"]:
        return parent / c["wf_runs"][symbol]
    runs = [p.parent for p in parent.glob("*/folds.csv")]
    if len(runs) > 1:
        raise ValueError("Specify wf_runs for " + symbol)
    return runs[0] if runs else None


def published(symbol, c):
    p = source(symbol, c)
    if p is None or not (p / "folds.csv").exists():
        return None
    info = load(p / "selection.json")
    if (
        info["ticker"] != symbol
        or not info["development_only"]
        or info["development_last_day"] > c["development_end"]
    ):
        raise ValueError("Out of bounds")
    t = (
        pd.read_csv(p / "trials.csv")
        .query("state=='COMPLETE' and reused_trial.isna()")
        .drop_duplicates(["window", "horizon"])
    )
    f = pd.read_csv(p / "folds.csv").merge(t, on="trial")
    f = f[f.variant.eq(f.best_variant)].copy()
    f["days"] = f.fold.map(lambda i: len(info["folds"][i]["validation_b"]))
    f["old_score"] = f.objective
    for _, u in f.groupby("trial"):
        if sorted(u.fold) != list(range(len(info["folds"]))):
            raise ValueError("Missing or duplicate fold")
        for r in u.itertuples():
            sp = info["folds"][r.fold]
            for k, tag in [("train", "train"), ("validation_a", "a"), ("validation_b", "b")]:
                if (getattr(r, tag + "_start"), getattr(r, tag + "_end")) != (sp[k][0], sp[k][-1]):
                    raise ValueError("Inconsistent WF dates")
    if symbol == "GAZP":
        # The primary candidate must use the unprotected version.
        z = f[f.trial == 53].sort_values("fold")
        if list(z.variant) != ["base"] * 3 or not (z.window.eq(1245) & z.horizon.eq(595)).all():
            raise ValueError("Unexpected trial 53")
        for r, (mode, th, scale) in zip(
            z.itertuples(),
            [
                ("close_only", 1.94614254, 0.18018491),
                ("close_only", 1.80315692, 0.16434583),
                ("reverse", 1.80315692, 0.13983434),
            ],
        ):
            pol = json.loads(r.policy)
            if (
                pol["mode"] != mode
                or pol["stop_bps"]
                or pol["take_bps"]
                or not np.allclose([pol["params"]["threshold"], pol["scale"]], [th, scale], atol=1e-7)
            ):
                raise ValueError("Wrong fold policy")
    return p, info, f


def legacy(symbol, c):
    folder = OLD / symbol
    meta = load(ROOT / f"models/mark_6/{symbol}/{symbol}_strategy.json")
    m = load(folder / "manifest.json")
    t = (
        pd.read_csv(folder / "scale_trials.csv")
        .query("state=='COMPLETE' and reused_trial.isna()")
        .sort_values("objective", ascending=False)
    )
    pairs = [(meta["window_trades"], meta["horizon_seconds"])] + list(zip(t.window, t.h))
    return pd.DataFrame(
        list(dict.fromkeys(pairs))[: max(5, min(c["legacy_n"], 10))], columns=["window", "horizon"]
    ).assign(
        package_run=meta["run_id"],
        history_run=m["run_id"],
        same_run=m["run_id"] == meta["run_id"],
        status="requires_common_WF",
    )


def output(t, d, scope):
    d.mkdir(parents=True, exist_ok=True)
    (d / "shortlist").mkdir(exist_ok=True)
    t.to_csv(d / "ranking.csv", index=False)
    t.to_csv(d / "shortlist/rank.csv", index=False)
    t[t.pareto].to_csv(d / "pareto.csv", index=False)
    ids = t.loc[t.eligible, "trial"].head(2).tolist()
    save(
        d / "selected_strategy.json",
        {
            "scope": scope,
            "champion": ids[0] if ids else "FLAT",
            "challenger": ids[1] if len(ids) > 1 else None,
            "live": False,
        },
    )
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    palette = ListedColormap(["#d84d47", "#daa553", "#5ba8ac", "#007665"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"width_ratios": [1.2, 1]})
    for a in [ax, ax2]:
        a.grid(alpha=0.14)
        a.set_axisbelow(True)
        a.scatter(t.window, t.horizon, c=t.fraction, cmap=palette, vmin=0, vmax=1, s=32)
        a.set(xlabel="W / trades", ylabel="H / seconds")
    focus = t[t.fraction.eq(1) | t.trial.isin(ids + [141])]
    if focus.empty:
        focus = t.head(4)
    for r in focus.itertuples():
        off = {53: (-20, 32), 86: (18, -27), 85: (-42, -8)}.get(r.trial, (7, 9))
        ax2.annotate(
            str(r.trial),
            (r.window, r.horizon),
            xytext=off,
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "lw": 0.45},
            fontsize=9,
        )
    ax2.set(
        xlim=(focus.window.min() - 90, focus.window.max() + 100),
        ylim=(focus.horizon.min() - 75, focus.horizon.max() + 85),
        title="Leading regions",
    )
    ax.set(title="All unique completed scales")
    fig.suptitle(scope + "  •  share of profitable blocks")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.colorbar(ax.collections[0], ax=[ax, ax2], ticks=[0.0, 1 / 3, 2 / 3, 1.0], pad=0.04)
    fig.savefig(d / "shortlist.png", dpi=150)
    plt.close(fig)
    return ids
