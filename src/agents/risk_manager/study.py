"""Development replay, diagnostic statistics and paired day resampling."""

from collections import defaultdict
import numpy as np
import pandas as pd
from . import Allocator, Instrument, Limits, History, estimate, log_growth

STYLES = {
    "R0": ("R0", 1.0),
    "R1_25": ("R1", 0.25),
    "R1_50": ("R1", 0.5),
    "R1_100": ("R1", 1.0),
    "R2_10": ("R2", 0.1),
    "R2_25": ("R2", 0.25),
    "R2_50": ("R2", 0.5),
    "R3_10": ("R3", 0.1),
    "R3_25": ("R3", 0.25),
    "R3_50": ("R3", 0.5),
    "R4": ("R4", 1.0),
}


def curve(rows, params):
    r = [row["r"] for row in rows]
    a = estimate(r, params["min_n"], params["scenario_loss"])
    out = []
    if a.f is None:
        return [dict(vars(a), f_grid=None, log_growth=None)]
    for f in sorted(set(np.linspace(0, 1, 101)) | {a.f}):
        growth = log_growth(np.array(r) / a.loss, f)
        out.append(
            dict(
                vars(a),
                f_grid=f,
                log_growth=growth if np.isfinite(growth) else None,
                ruin=not np.isfinite(growth),
                raw_w=f / a.loss,
                stress_w=f / a.stress,
            )
        )
    return out


def past_risk(batches, cfg):
    """Daily close-to-close marks, synchronized by day. Never use same-day closes."""
    marks = defaultdict(dict)
    for batch in batches:
        for e in batch:
            if e.price_observed is not None:
                marks[e.session_date][e.instrument] = e.price_observed
    px = (
        pd.DataFrame.from_dict(marks, orient="index")
        .reindex(columns=cfg["instruments"])
        .sort_index()
    )
    r = px.pct_change(fill_method=None).dropna()
    rows = []
    for day in px.index:
        h = r[r.index < day]
        if len(h) < 3:
            continue
        raw = h.cov().values
        cov = 0.6 * raw + 0.4 * np.diag(np.diag(raw))
        sd = np.sqrt(cov.diagonal())
        denom = np.outer(sd, sd)
        cor = np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom > 0)
        for i, s in enumerate(px):
            for j, t in enumerate(px):
                rows.append(
                    dict(
                        session_date=day,
                        asof=h.index[-1],
                        n=len(h),
                        left=s,
                        right=t,
                        cov=cov[i, j],
                        corr=cor[i, j],
                    )
                )
    return pd.DataFrame(
        rows, columns=["session_date", "asof", "n", "left", "right", "cov", "corr"]
    )


def paths(batches, coverage, units, cfg, capital, cost, cap, style, mode, cache=None):
    specs = {s: Instrument(**v) for s, v in cfg["instruments"].items()}
    limits = Limits(**(cfg["limits"] | dict(gross_cap=cap, roundtrip_bps=cost)))
    alloc = Allocator(capital, specs, limits, mode)
    b = alloc.book
    hist = History(cfg["sizing"])
    kind, fraction = STYLES[style]
    if cache is not None:
        hist.cache = cache.setdefault(0, {})

    def sizer(e, side, w):
        return hist.size(e, side, kind, fraction, w)

    i = 0
    series = []
    for batch in batches:
        e = batch[0]
        if kind in {"R2", "R3"}:
            while i < len(units) and units[i]["exit_ts_ns"] < e.ts:
                x = units[i]
                # Each prefix cache is shared across runs of one cost scenario.
                hist.cache = {}
                hist.add(x["regime_id"], x["side"], x["r"])
                i += 1
                if cache is not None:
                    hist.cache = cache.setdefault(i, {})
        alloc.replay(batch, sizer)
        eq = b.equity
        gross = b.gross
        series.append(
            dict(
                session_date=e.session_date,
                fold_id=e.fold_id,
                ts_ns=e.ts,
                equity=eq,
                pre_equity=alloc.pre_equity,
                pre_gross=alloc.pre_gross,
                gross=gross,
                net=eq - b.cash,
                positions=sum(bool(q) for q in b.qty.values()),
                gross_x=gross / eq if eq > 0 else 0.0,
                fees=b.fees,
                funding=b.funding,
                turnover=b.turnover,
                fills=len(b.fills),
                episodes=len(b.episodes),
                kill=b.kill or "",
                unresolved=len(b.liquidate),
                breach=alloc.pre_gross > max(0.0, alloc.pre_equity) * cap,
                ruin=b.ruin,
            )
        )
    path = pd.DataFrame(series)
    path["seconds"] = (-path.ts_ns.diff(-1) / 1e9).where(
        path.session_date == path.session_date.shift(-1), 0.0
    )
    days = (
        coverage[coverage.included][["session_date", "fold_id"]]
        .copy()
        .reset_index(drop=True)
    )
    daily = days.merge(
        path.groupby("session_date", as_index=False).last().drop(columns=["fold_id"]),
        on="session_date",
        how="left",
    )
    for col in ("equity", "fees", "funding", "turnover", "fills", "episodes"):
        daily[col] = daily[col].ffill().fillna(capital if col == "equity" else 0.0)
    daily["return"] = (
        daily.equity / daily.equity.shift(fill_value=capital).where(lambda x: x > 0) - 1
    )
    daily["no_trade"] = daily.fills.diff().fillna(daily.fills).eq(0)
    return alloc, path, daily


def summarize(a, path, daily, meta, gaps):
    b = a.book
    metrics = []
    overlap = []
    shocks = []
    capital = meta["capital"]
    eps = pd.DataFrame(b.episodes, columns=["fold_id", "net_pnl"])
    rej = pd.DataFrame(a.rejected, columns=["fold_id", "denied_rub", "partial", "leg"])
    for fold in [*daily.fold_id.unique(), None]:
        d = daily if fold is None else daily[daily.fold_id == fold]
        x = path if fold is None else path[path.fold_id == fold]
        net = eps.net_pnl if fold is None else eps.loc[eps.fold_id == fold, "net_pnl"]
        rejected = rej if fold is None else rej[rej.fold_id == fold]
        idx = d.index[0]

        def change(col):
            return d[col].iloc[-1] - (daily.at[idx - 1, col] if idx else 0.0)

        start = daily.at[idx - 1, "equity"] if idx else capital
        eq = np.r_[start, x[["pre_equity", "equity"]].to_numpy().ravel()]
        r = d["return"].dropna().to_numpy()
        profit = eq[-1] - start
        losses = -net[net < 0].sum()
        seconds = x.seconds.sum()
        weights = x.seconds if seconds else np.ones(len(x))

        def avg(col):
            return np.average(col, weights=weights) if len(x) else 0.0

        row = meta | dict(fold_id=fold if fold is not None else "ALL")
        fees = change("fees")
        funding = change("funding")
        bad = (eq <= 0).any()
        metrics.append(
            row
            | dict(
                start=start,
                end=eq[-1],
                net_pnl=profit,
                gross_pnl=profit + fees + funding,
                net_return=profit / start if start > 0 else np.nan,
                geo_day=(eq[-1] / start) ** (1 / len(d)) - 1 if not bad else np.nan,
                max_dd=(
                    b.min_dd
                    if fold is None
                    else np.min(eq / np.maximum.accumulate(eq) - 1)
                    if start > 0
                    else np.nan
                ),
                downside=np.sqrt(np.mean(np.minimum(r, 0) ** 2)) if len(r) else np.nan,
                es95=np.mean(np.sort(r)[: int(np.ceil(0.05 * len(r)))])
                if len(r) >= 20
                else np.nan,
                worst_day=min(r, default=np.nan),
                days=len(d),
                no_trade_days=d.no_trade.sum(),
                fees=fees,
                funding=funding,
                turnover=change("turnover"),
                fills=change("fills"),
                episodes=change("episodes"),
                pf=net[net > 0].sum() / losses if losses else np.nan,
                avg_gross_x=avg(x.gross_x),
                max_gross_x=x.gross_x.max(),
                time_in_market=avg(x.positions > 0),
                peak_positions=x.positions.max(),
                denied_rub=rejected.denied_rub.sum(),
                unfilled=int((rejected.partial == False).sum()),
                partial=int((rejected.partial == True).sum()),
                executed=sum(
                    1
                    for f in b.fills
                    if f["entry"] and (fold is None or f["fold_id"] == fold)
                ),
                gap_breaches=x.breach.sum(),
                peak_pre_x=(x.pre_gross / x.pre_equity.where(x.pre_equity > 0)).max(),
                unresolved_events=(x.unresolved > 0).sum(),
                kill_events=(x.kill != "").sum(),
                end_positions=int(x.positions.iloc[-1]) if len(x) else None,
                ruin=bad,
            )
        )
        for n, g in x.groupby("positions"):
            overlap.append(
                row
                | dict(
                    positions=n,
                    observations=len(g),
                    seconds=g.seconds.sum(),
                    time_share=g.seconds.sum() / seconds if seconds else np.nan,
                )
            )
        for gap in gaps:
            if not len(x):
                continue
            # Simultaneously adverse for longs and shorts, liquidation charged once.
            post = x.equity - gap * x.gross - (x.gross - gap * x.net) * b.limits.fee
            shocks.append(
                row
                | dict(
                    gap=gap,
                    min_equity=post.min(),
                    max_loss_fraction=(
                        (x.equity - post) / x.equity.where(x.equity > 0)
                    ).max(),
                    stressed_dd=(post / np.maximum(x.equity.cummax(), start) - 1).min(),
                    ruin=(post <= 0).any(),
                    over_cap=int(
                        ((x.gross - gap * x.net) > meta["gross_cap"] * post).sum()
                    ),
                )
            )
    metrics[-1]["worst_fold"] = min(v["net_return"] for v in metrics[:-1])
    return metrics, overlap, shocks


def paired(days, params):
    rows = []
    rng = np.random.default_rng(params["seed"])
    for keys, g in days.groupby(["capital", "cost_bps", "gross_cap"]):
        mat = g.pivot(index="session_date", columns="variant", values="return")
        if mat.isna().any().any() or "R0" not in mat:
            continue
        n = len(mat)
        k = min(n, params["block"])
        starts = rng.integers(0, n, size=(params["samples"], int(np.ceil(n / k))))
        idx = ((starts[:, :, None] + np.arange(k)) % n).reshape(params["samples"], -1)[
            :, :n
        ]
        control = np.prod(1 + mat.R0.values[idx], axis=1)
        for name in mat:
            delta = np.prod(1 + mat[name].values[idx], axis=1) - control
            lo, med, hi = np.quantile(delta, [0.025, 0.5, 0.975])
            rows.append(
                dict(
                    capital=keys[0],
                    cost_bps=keys[1],
                    gross_cap=keys[2],
                    variant=name,
                    n_days=n,
                    block=k,
                    delta_p025=lo,
                    delta_median=med,
                    delta_p975=hi,
                )
            )
    return pd.DataFrame(rows)


def matched(metrics):
    overall = metrics[metrics.fold_id == "ALL"].copy()
    out = []
    for _, g in overall.groupby(["capital", "cost_bps"]):
        control = g[g.variant.isin(["R0", "R1_25", "R1_50"])]
        if control.empty:
            continue
        for x in g.itertuples():
            ref = control.loc[(control.avg_gross_x - x.avg_gross_x).abs().idxmin()]
            out.append(
                dict(
                    run=x.run,
                    control=ref.run,
                    avg_gross_x=x.avg_gross_x,
                    ref_x=ref.avg_gross_x,
                    comparable=abs(x.avg_gross_x - ref.avg_gross_x)
                    <= max(0.01, 0.1 * ref.avg_gross_x),
                    delta_return=x.net_return - ref.net_return,
                    delta_dd=x.max_dd - ref.max_dd,
                    retention=x.episodes / ref.episodes if ref.episodes else np.nan,
                )
            )
    return pd.DataFrame(out)


def leverage_review(metrics, cfg, eligible):
    """Compare each leveraged replay to the same family at 1x. Never auto-promote."""
    rows = []
    total = metrics[metrics.fold_id == "ALL"]
    for (name, capital), g in total.groupby(["variant", "capital"]):
        ref = g[g.gross_cap == 1].set_index("cost_bps")
        for cap, block in g.groupby("gross_cap"):
            if 6 not in set(block.cost_bps) or 6 not in ref.index:
                continue
            x = block.set_index("cost_bps").loc[6]
            folds = metrics[
                (metrics.variant == name)
                & (metrics.capital == capital)
                & (metrics.fold_id != "ALL")
                & (metrics.gross_cap == cap)
            ]
            checks = dict(
                integrated_coverage=bool(eligible),
                enough_history=x.days >= 30 and folds.fold_id.nunique() >= 3,
                have_stress={6, 8, 12} <= set(block.cost_bps),
                positive_control=(ref.net_return > 0).all(),
                positive_folds=(folds.net_return > 0).all(),
                clean_limits=not (
                    block.ruin.any()
                    or block.gap_breaches.any()
                    or block.unresolved_events.any()
                    or block.end_positions.any()
                    or block.kill_events.any()
                ),
                within_dd=(block.max_dd >= -cfg["limits"]["max_drawdown"]).all(),
            )
            rows.append(
                dict(
                    variant=name,
                    capital=capital,
                    gross_cap=cap,
                    net_return=x.net_return,
                    delta_vs_1x=x.net_return - ref.loc[6, "net_return"],
                    max_dd=x.max_dd,
                    avg_x=x.avg_gross_x,
                    peak_before=x.peak_pre_x,
                    peak_after=x.max_gross_x,
                    funding=x.funding,
                    worst_cost_net=block.net_return.min(),
                    worst_fold_cost=folds.net_return.min(),
                    review_only=all(checks.values()),
                    failed_checks="|".join(k for k, v in checks.items() if not v),
                )
            )
    return pd.DataFrame(rows)
