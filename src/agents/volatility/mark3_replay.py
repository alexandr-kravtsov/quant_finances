import numpy as np, pandas as pd
from .mark3_gate import decide, target, score
from .mark3_forecast import N


def proposal(tf, w, intended, policy, cost):
    s = (tf["p_up"] - tf["p_down"]) / tf["signal_scale"]
    p = policy["params"]
    mode = policy["mode"]
    if mode == "utility":
        a = policy["_grid"]
        mu = tf["mu_bps"]
        v = a * mu - p["risk"] * a * a - (cost / 2 + p["edge"]) * abs(a - w)
        v[abs(a - w) < p["band"]] = -np.inf
        i = v.argmax()
        return float(a[i]) if v[i] > w * mu - p["risk"] * w * w + 1e-12 else intended
    if mode not in ("reverse", "close_only"):
        raise ValueError(mode)
    if abs(s) < p["threshold"]:
        return intended
    if mode == "close_only" and intended:
        return 0 if intended * s < 0 else intended
    return float(np.sign(s))


def prepare(df, tape, dates, policy):
    policy = policy.copy()
    policy["_exit_times"] = {}
    if policy["mode"] == "utility":
        step = policy["params"]["step"]
        policy["_grid"] = np.arange(round(2 / step) + 1) * step - 1
    days = []
    for date in dates:
        day = df[df.session_date == date]
        if date not in tape:
            if len(day):
                raise ValueError("missing tape " + date)
            days.append((date, [], None))
            continue
        t, p = tape[date]
        from src.tradeflow import session_clock as clock
        exit_plan = clock.plan(date,t,p)
        cutoff = exit_plan.at
        policy.setdefault("_exit_times",{})[date] = cutoff
        close = (exit_plan.ts,exit_plan.price)
        events = []
        for r in day.to_dict("records"):
            d = r["decision_ts_ns"]
            if d >= cutoff:
                continue
            j = t.searchsorted(d, "right")
            fill = (int(t[j]), p[j]) if j < len(t) and t[j] < cutoff and t[j] - d <= 5 * N else None
            events.append((r, fill))
        days.append((date, events, close))
    return days, policy


def run(ctx, cfg, cost, state=False, detail=False):
    days, policy = ctx
    C = cfg["capital"]
    cash = C
    lot = cfg["lot"]
    q = 0
    intended = 0
    peak = C
    dd = 0
    fills = []
    episodes = []
    daily = []
    trace = []
    scores = []
    offered = accepted = 0
    pending = -1

    def mark(px):
        nonlocal peak, dd
        eq = cash + q * px * lot
        if eq <= 0:
            raise ValueError("equity")
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
        return eq

    entry = None

    def execute(new, fill, why, eid, ts):
        nonlocal cash, q, entry
        ft, px = fill
        for to in [0, new] if q * new < 0 else [new]:
            if to == q:
                continue
            if not q:
                entry = (
                    eid,
                    ft,
                    cash,
                    np.sign(to),
                    len(fills),
                    r.get("regime_id", "UNKNOWN"),
                )
            value = (to - q) * px * lot
            fee = abs(value) * cost / 20000
            cash -= value + fee
            fills.append(
                dict(
                    day=date,
                    event_id=eid,
                    submitted_ts_ns=ts,
                    filled_ts_ns=ft,
                    price=px,
                    price_source="next_trade_proxy",
                    q_before=q,
                    q_after=to,
                    delta_lots=to - q,
                    side="buy" if to > q else "sell",
                    turnover=abs(value),
                    fee=fee,
                    reason=why,
                    equity=cash + to * px * lot,
                )
            )
            q = to
            if not q:
                key, start, initial, side, ix, reg = entry
                fees = sum(x["fee"] for x in fills[ix:])
                episodes.append(
                    dict(
                        day=date,
                        event_id=key,
                        exit_id=eid,
                        side=side,
                        regime_id=reg,
                        entry_ts_ns=start,
                        exit_ts_ns=ft,
                        duration_s=(ft - start) / N,
                        net=cash - initial,
                        gross=cash - initial + fees,
                        fees=fees,
                    )
                )
            mark(px)

    for date, events, close in days:
        start = cash
        total = len(fills)
        for r, fill in events:
            ts = r["decision_ts_ns"]
            px = r["price_observed"]
            eid = r["event_id"]
            eq = mark(px)
            if ts < pending or not r["ready"]:
                if detail:
                    trace.append(
                        dict(
                            event_id=eid,
                            action="HOLD",
                            gate_reason="PENDING" if ts < pending else "TF_UNAVAILABLE",
                            q_before=q,
                            target_lots=q,
                        )
                    )
                continue
            w = q * px * lot / eq
            a = proposal(r, w, intended, policy, cost)
            if abs(a - intended) < 1e-10:
                continue
            size = int(eq * abs(a) / (lot * px))
            # Reserve commission for both legs and pending close at observed price.
            cap = max(
                0,
                int(
                    (eq - abs(q) * lot * px * cost / 20000)
                    / (lot * px * (1 + cost / 20000))
                ),
            )
            new = int(np.sign(a)) * min(size, cap)
            if new == q:
                continue
            why = "TF"
            if state and new * q < 0:
                power = abs(r["p_up"] - r["p_down"]) / r["signal_scale"]
                if power < cfg["weak"]:
                    new = q
                    why = "WEAK_HOLD"
                elif power < cfg["strong"]:
                    new = 0
                    why = "MODERATE_CLOSE"
            act = (
                "HOLD"
                if new == q
                else "CLOSE"
                if not new
                else "REVERSE"
                if new * q < 0
                else ("OPEN_LONG" if new > 0 else "OPEN_SHORT")
                if not q
                else "INCREASE"
                if abs(new) > abs(q)
                else "REDUCE"
            )
            side = int(np.sign(new))
            vol = dict(r, ready=r["vol_ready"])
            intent = dict(action=act, desired_side=side, q_before=q, event_id=eid)
            g = decide(r, vol, intent, cfg)
            if act in ("OPEN_LONG", "OPEN_SHORT", "REVERSE", "INCREASE"):
                offered += 1
                accepted += int(g["allow_new_risk"])
                if detail:
                    scores.append((r, side))
            dest = target(q, new, g)
            if detail:
                trace.append(
                    dict(
                        event_id=eid,
                        action=act,
                        state_reason=why,
                        gate_reason=g["reason"],
                        q_before=q,
                        proposed=new,
                        target_lots=dest,
                        status="hold" if dest == q else "filled" if fill else "expired",
                    )
                )
            if dest != q:
                pending = fill[0] if fill else ts + 5 * N
                if fill:
                    execute(dest, fill, why + "_" + g["reason"], eid, ts)
                    intended = a if dest else 0
        if q:
            if close is None:
                raise ValueError(
                    "UNRESOLVED cutoff " + date + " — no fresh trade within 5s"
                )
            execute(
                0,
                close,
                "cutoff",
                date + "_cutoff",
                policy["_exit_times"][date],
            )
            intended = 0
        daily.append(
            dict(
                day=date,
                equity=cash,
                net=cash - start,
                ret=cash / start - 1,
                fills=len(fills) - total,
                missing=date not in cfg["available_days"],
                events=len(events),
            )
        )
    fees = sum(x["fee"] for x in fills)
    net = cash - C
    assert abs(sum(x["net"] for x in episodes) - net) < 0.001
    v = np.array([x["net"] for x in episodes])
    losses = -v[v < 0].sum()
    m = dict(
        net=net,
        gross=net + fees,
        fees=fees,
        total_return=net / C,
        drawdown=dd,
        peak=peak,
        fills=len(fills),
        episodes=len(v),
        turnover=sum(x["turnover"] for x in fills),
        days=len(days),
        traded_days=sum(x["fills"] > 0 for x in daily),
        proposals=offered,
        accepted=accepted,
        acceptance=accepted / offered if offered else np.nan,
        expectancy=v.mean() if len(v) else np.nan,
        win_rate=(v > 0).mean() if len(v) else np.nan,
        pf=v[v > 0].sum() / losses if losses else np.nan,
    )
    return m, episodes, fills, daily, trace, scores
