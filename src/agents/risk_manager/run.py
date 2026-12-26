"""Entry point: python -m src.agents.risk_manager.run --mode smoke"""

from argparse import ArgumentParser
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from uuid import uuid4
import pandas as pd
import numpy as np
from .inputs import baseline, synthetic, prepare, fixed_units, table, digest
from .study import (
    leverage_review,
    STYLES,
    paths,
    summarize,
    curve,
    past_risk,
    matched,
    paired,
)
from .contracts import Limits

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/risk/mark1.json"
OUT = ROOT / "research/risk/mark_1/outputs"


def save_frame(path, rows, columns=()):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if df.empty and not len(df.columns):
        df = pd.DataFrame(columns=columns)
    df.to_csv(path, index=False, float_format="%.12g")


def plot(out, detail, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.style.context("dark_background"):
        for col, file, ylabel in [
            ("equity", "equity.png", "Net equity / initial − 1"),
            ("gross_x", "exposure.png", "Gross / equity, ×"),
        ]:
            fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
            fig.patch.set_facecolor("#101927")
            ax.set_facecolor("#101927")
            for key, color in zip(
                ["R0", "R2_25", "R3_25", "R4", "R5_joint_R0", "R5_first_R0"],
                ["#ffffff", "#29dfc2", "#ffbf67", "#938bff", "#eb7399", "#40bbff"],
            ):
                x = detail.get(key)
                if x is None:
                    continue
                y = x[col] / x["capital"] - 1 if col == "equity" else x[col]
                ax.step(
                    np.arange(len(x)), y, where="post", lw=1.3, color=color, label=key
                )
            if col == "equity":
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.12)
            ax.set_title(
                f"JERICHON     /     {mode.upper()}     •     1× cap     •     6 bps",
                loc="left",
                pad=14,
            )
            ax.set_xlabel("Observation batch (irregular time)")
            ax.set_ylabel(ylabel)
            ax.legend(ncol=3, fontsize=8, loc="best")
            fig.savefig(out / file, dpi=145)
            plt.close(fig)


def choose(metrics, cfg, mode, complete):
    """Pre-declared development comparisons. No ranking on smoke/legacy or leveraged returns."""
    base = cfg["grid"]["selection_capital"]
    d = metrics[(metrics.capital == base) & (metrics.gross_cap == 1)]
    res = {
        "variant": "R0",
        "gross_cap": 1.0,
        "capital": base,
        "cost_bps": 6,
        "reason": "fixed_control",
        "eligible": [],
        "status": "research_only",
    }
    if mode != "integrated" or not complete:
        res["reason"] = "diagnostic_or_incomplete"
        return res
    ref = d[(d.variant == "R0") & (d.fold_id == "ALL")].set_index("cost_bps")
    if not {6, 8, 12} <= set(ref.index) or ref.loc[6, "days"] < 30:
        return res
    scores = {}
    for name, g in d.groupby("variant"):
        rows = g[g.fold_id == "ALL"].set_index("cost_bps")
        folds = g[(g.fold_id != "ALL") & (g.cost_bps == 6)]
        if len(folds) < 3 or set(rows.index) != set(ref.index):
            continue
        if (
            (rows.net_return > ref.net_return).all()
            and (rows.net_return > 0).all()
            and (rows.max_dd >= ref.max_dd).all()
            and (rows.avg_gross_x <= ref.avg_gross_x * 1.10).all()
            and (rows.episodes >= ref.episodes * 0.70).all()
            and (folds.net_return > 0).all()
            and not (
                rows.ruin.any()
                or rows.end_positions.any()
                or rows.unresolved_events.any()
                or rows.gap_breaches.any()
            )
        ):
            scores[name] = float(folds.net_return.min())
    if scores:
        res.update(
            variant=max(scores, key=scores.get),
            eligible=sorted(scores),
            reason="best_worst_fold_development",
        )
    return res


from src.tradeflow import session_clock as clock

def run(
    mode="smoke",
    config=DEFAULT_CONFIG,
    root=ROOT,
    events=None,
    calendar=None,
    output=OUT,
    grid="quick",
    details="base",
):
    cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    if cfg["schema_version"] != 1:
        raise ValueError("schema_version")
    limits = Limits(**cfg["limits"])
    g = cfg["grid"]
    base = g["selection_capital"]
    if (
        base not in g["capital"]
        or 1 not in g["gross_cap"]
        or 6 not in g["roundtrip_bps"]
    ):
        raise ValueError("need selection capital, 1x, 6 bps")
    for cap in g["gross_cap"]:
        Limits(**(cfg["limits"] | dict(gross_cap=cap)))
    if any(
        len(set(g[k])) != len(g[k]) for k in ("capital", "roundtrip_bps", "gross_cap")
    ):
        raise ValueError("duplicate grid values")
    if mode == "smoke":
        d, cal, hashes = synthetic(cfg)
    elif mode == "baseline":
        d, cal, hashes = baseline(Path(root), cfg)
    elif mode == "integrated":
        if not events or not calendar:
            raise ValueError("integrated requires --events and --calendar")
        d, cal = table(Path(events)), table(Path(calendar))
        hashes = {"events": digest(events), "calendar": digest(calendar)}
    else:
        raise ValueError(mode)
    if "fold_id" in cal and "ALL" in set(cal.fold_id.astype(str)):
        raise ValueError("ALL is reserved")
    batches, coverage = prepare(d, cal, cfg)
    rid = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + mode
        + "_"
        + uuid4().hex[:8]
    )
    out = Path(output) / rid
    out.mkdir(parents=True, exist_ok=False)

    def write(name, obj):
        (out / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    warnings = []
    if mode == "baseline":
        warnings.append(
            "Legacy sign proxy on common fill days only. Sparse marks. Not Mark 8, NOT a reproduction of the reference return."
        )
    if mode == "smoke":
        warnings.append("Synthetic inputs. No evidence of performance.")
    if coverage[coverage.included].missing.ne("").any():
        warnings.append("Missing included instrument-days")
    if "sigma_clock_bps" not in d or "H_seconds" not in d:
        warnings.append("R4 uses fixed fallback without clock sigma and H")
    if "regime_id" not in d or set(d.regime_id.dropna()) <= {"UNKNOWN"}:
        warnings.append("R3 falls back to global without known regime")
    if "volume_lots" not in d:
        warnings.append("No volume caps in source")
    manifest = dict(
        session_contract=clock.contract() if mode == "baseline" else "external_or_synthetic",
        run_id=rid,
        mode=mode,
        grid=grid,
        details=details,
        schema_version=1,
        inputs=hashes,
        code_sha256={
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        config_sha256=digest(config),
        batches=len(batches),
        events=sum(map(len, batches)),
        first_ts_ns=batches[0][0].ts,
        last_ts_ns=batches[-1][0].ts,
        warnings=warnings,
        stage="development_only",
        state="started",
    )
    write("manifest.json", manifest)
    write("config.json", cfg)
    if mode == "baseline":
        source = d[d.session_date.isin(coverage.loc[coverage.included, "session_date"])]
        save_frame(out / "legacy_events.csv", source)
        save_frame(
            out / "legacy_calendar.csv",
            coverage.loc[coverage.included, ["session_date", "fold_id"]],
        )
    save_frame(out / "coverage.csv", coverage)
    save_frame(out / "past_covariance.csv", past_risk(batches, cfg))
    if mode == "smoke":
        save_frame(out / "example_events.csv", d)
        save_frame(out / "example_calendar.csv", cal)
    metrics, overlaps, shocks, days, curves, units_all = [], [], [], [], [], []
    charts = {}
    regimes = []
    costs = g["roundtrip_bps"] if grid != "quick" else [6]
    capitals = g["capital"] if grid != "quick" else [base]
    caps = g["gross_cap"] if grid != "quick" else sorted({1, max(g["gross_cap"])})
    for cost in costs:
        units = fixed_units(batches, cost, limits.entry_wait_s)
        cache = {}
        units_all.extend(x | dict(cost_bps=cost) for x in units)
        curves.extend(x | dict(cost_bps=cost) for x in curve(units, cfg["sizing"]))
        for capital, cap in product(capitals, caps):
            candidates = (
                list(product(STYLES, ["static", "first", "joint"]))
                if cap == 1 or grid == "full"
                else [
                    ("R0", "static"),
                    ("R0", "first"),
                    ("R0", "joint"),
                    ("R2_25", "static"),
                    ("R3_25", "joint"),
                ]
            )
            for style, allocation in candidates:
                variant = (
                    style
                    if allocation == "static"
                    else "R5_" + allocation + "_" + style
                )
                name = f"{variant}_C{capital}_B{cost:g}_X{cap:g}"
                meta = dict(
                    run=name,
                    variant=variant,
                    capital=capital,
                    cost_bps=cost,
                    gross_cap=cap,
                )
                a, path, daily = paths(
                    batches,
                    coverage,
                    units,
                    cfg,
                    capital,
                    cost,
                    cap,
                    style,
                    allocation,
                    cache,
                )
                ms, ov, sh = summarize(a, path, daily, meta, g["gaps"])
                metrics.extend(ms)
                overlaps.extend(ov)
                shocks.extend(sh)
                days.append(
                    daily[
                        ["session_date", "fold_id", "equity", "return", "no_trade"]
                    ].assign(**meta)
                )
                b = a.book
                grouped = {}
                for ep in b.episodes:
                    key = (ep["fold_id"], ep["regime_id"], ep["side"])
                    grouped.setdefault(key, []).append(ep["net_pnl"])
                for (fold, regime, side), pnl in grouped.items():
                    regimes.append(
                        meta
                        | dict(
                            fold_id=fold,
                            regime_id=regime,
                            side=side,
                            episodes=len(pnl),
                            pnl=sum(pnl),
                            worst=min(pnl),
                        )
                    )
                standard = capital == base and cost == 6 and cap == 1
                if standard and variant in {
                    "R0",
                    "R2_25",
                    "R3_25",
                    "R4",
                    "R5_first_R0",
                    "R5_joint_R0",
                }:
                    charts[variant] = path.assign(capital=capital)
                if (
                    details == "all"
                    or standard
                    or (
                        capital == base
                        and cost == 6
                        and style == "R0"
                        and allocation == "static"
                    )
                ):
                    folder = out / "detail" / name
                    folder.mkdir(parents=True)
                    save_frame(folder / "equity.csv", path)
                    save_frame(
                        folder / "replay_fills.csv",
                        b.fills,
                        ["event_id", "delta_lots", "price", "fee"],
                    )
                    save_frame(
                        folder / "episodes.csv",
                        b.episodes,
                        ["instrument", "net_pnl", "r"],
                    )
                    save_frame(
                        folder / "conditional_sizes.csv",
                        a.requests,
                        ["event_id", "multiplier", "source"],
                    )
                    save_frame(
                        folder / "rejected_orders.csv",
                        a.rejected,
                        ["event_id", "reason", "denied_rub"],
                    )
            print(
                f"{mode}  {capital:g} RUB  {cost:g} bps  cap {cap:g}x  ({len(candidates)} variants)",
                flush=True,
            )
    days = pd.concat(days, ignore_index=True)
    metrics = pd.DataFrame(metrics)
    for filename, data in [
        ("portfolio_metrics", metrics),
        ("overlap", overlaps),
        ("shock_scenarios", shocks),
        ("daily", days),
        ("fixed_unit_episodes", units_all),
        ("optimal_f_curve", curves),
        ("matched_exposure", matched(metrics)),
        ("paired_bootstrap", paired(days, cfg["bootstrap"])),
        ("regime_side", regimes),
    ]:
        save_frame(
            out / (filename + ".csv"), data, ["run", "fold_id", "instrument", "r"]
        )
    complete = (
        coverage.missing.eq("").all() and coverage.included.all() and grid != "quick"
    )
    review = leverage_review(metrics, cfg, mode == "integrated" and complete)
    save_frame(out / "leverage_review.csv", review)
    choice = choose(metrics, cfg, mode, complete)
    choice["history_count"] = sum(x["cost_bps"] == 6 for x in units_all)
    v = choice["variant"]
    choice.update(
        settings=cfg,
        mode=mode,
        asof_ns=manifest["last_ts_ns"],
        run_id=rid,
        allocation=v.split("_")[1] if v.startswith("R5_") else "static",
        style=v.split("_", 2)[-1] if v.startswith("R5_") else v,
    )
    write("frozen_allocator.json", choice)
    plot(out, charts, mode)
    manifest.update(state="complete", comparisons=int((metrics.fold_id == "ALL").sum()))
    write("manifest.json", manifest)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["smoke", "baseline", "integrated"], default="smoke"
    )
    parser.add_argument(
        "--grid", choices=["quick", "standard", "full"], default="quick"
    )
    parser.add_argument("--details", choices=["base", "all"], default="base")
    for arg, default in [
        ("root", ROOT),
        ("config", DEFAULT_CONFIG),
        ("events", None),
        ("calendar", None),
        ("output", OUT),
    ]:
        parser.add_argument("--" + arg, type=Path, default=default)
    print(run(**vars(parser.parse_args())))
