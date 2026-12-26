"""One causal tape replay. Policy orders use decision marks. Future ticks live only in accounting."""

from src.tradeflow import session_clock as clock
from dataclasses import dataclass
from math import floor

import numpy as np
import pandas as pd

from .mark8_policy import NS, Event, Policy, sign
from .mark8_reports import BINS, EDGES, ZONE


def gated(pred, gate):
    """Match a Volatility GateDecision exactly. Unavailable never means liquidate."""
    if not pred.event_id.is_unique:
        raise ValueError("Duplicate forecast")
    if gate is None:
        return np.ones(len(pred), bool), np.full(len(pred), "off", object)
    required = [
        "event_id",
        "decision_ts_ns",
        "H_seconds",
        "available_ts_ns",
        "ready",
        "allow_new_risk",
        "reason",
    ]
    if not set(required) <= set(gate) or not gate.event_id.is_unique:
        raise ValueError("Invalid GateDecision schema")
    if not all(pd.api.types.is_bool_dtype(gate[k]) for k in ["ready", "allow_new_risk"]):
        raise TypeError("Boolean gate columns required")
    gate = gate.copy()
    for col in ["decision_ts_ns", "available_ts_ns"]:
        if not pd.api.types.is_integer_dtype(gate[col]):
            raise ValueError("Use int64 nanoseconds")
        gate[col] = gate[col].astype("Int64")
    h = gate.set_index("event_id").reindex(pred.event_id)
    ok = (
        h.ready.eq(True)
        & h.decision_ts_ns.eq(pred.decision_ts_ns.values)
        & h.H_seconds.eq(pred.H_seconds.values)
        & h.available_ts_ns.le(pred.decision_ts_ns.values)
    ).fillna(False)
    for col in ("instrument", "fold_id", "schema_version"):
        if col in pred and col in gate:
            ok &= h[col].eq(pred[col].values).fillna(False)
    return (ok & h.allow_new_risk.eq(True)).fillna(False).to_numpy(bool), np.where(
        ok, h.reason.fillna("gate"), "UNAVAILABLE"
    )


@dataclass
class Session:
    day: str
    t: np.ndarray
    price: np.ndarray
    events: list
    j: np.ndarray
    bins: np.ndarray
    cutoff: int
    close: int
    early: bool
    rule: str = "observed23"


def sessions(pred, raw, days, c, gate=None):
    if pred.decision_ts_ns.duplicated().any() or not pred.decision_ts_ns.is_monotonic_increasing:
        raise ValueError("Unsorted predictions")
    pred = pred.copy()
    pred["gate_ok"], pred["gate_reason"] = gated(pred, gate)
    if gate is not None and "allow_short" in gate:
        # Directional GateDecision. Each side still checks ID, clock, readiness and H.
        pred["gate_ok"], pred["gate_reason"] = gated(pred, gate.assign(allow_new_risk=True))
        for side in ["short", "long"]:
            pred["allow_" + side], pred["why_" + side] = gated(
                pred, gate.assign(allow_new_risk=gate["allow_" + side], reason=gate["why_" + side])
            )

    days = list(days)
    if days != sorted(set(days)):
        raise ValueError("Dates must be strictly increasing")
    out = []
    for day in days:
        t, p = raw[day][:2] if day in raw else (np.array([], dtype=np.int64), np.array([]))
        mid = pd.Timestamp(day, tz=ZONE).value
        key = c.get("exit_mode",clock.mode())
        if key == "observed23":
            cutoff = clock.cutoff_ns(day,"23:00")
            close = clock.resolve(t,p,cutoff)
            limit = int(np.searchsorted(t,cutoff)) + (close >= 0)
            rule = key
        else:
            exit_order = clock.plan(day,t,p,key)
            cutoff, close, rule = exit_order.at, exit_order.index, exit_order.rule
            limit = close+1
        t, p = t[:limit], p[:limit]
        bins = np.searchsorted(EDGES, (t - mid) // (60 * NS), side="right")
        z = pred[pred.session_date.eq(day) & pred.decision_ts_ns.lt(cutoff)].copy()
        idx = np.searchsorted(t, z.decision_ts_ns, "right")
        if len(idx) and (
            (idx == 0).any()
            or not np.array_equal(t[idx - 1], z.decision_ts_ns.to_numpy())
            or not np.allclose(p[idx - 1], z.price_observed)
        ):
            raise ValueError("Raw snapshot alignment")
        z["minute"] = (z.decision_ts_ns - mid) // (60 * NS)
        open0 = mid + 7 * 3600 * NS
        k = np.searchsorted(t, open0)
        early = bool(k < len(t) and t[k] - open0 <= c["open_tolerance_sec"] * NS)
        out.append(Session(day, t, p, list(z.itertuples(index=False)), idx, bins, cutoff, close, early, rule))
    return out


def reference(policy, h):
    return {
        "mode": policy["mode"],
        "params": policy["params"],
        "entry": policy["params"].get("threshold", 1.0),
        "h": h,
        "stop_bps": policy.get("stop_bps", 0.0),
        "take_bps": policy.get("take_bps", 0.0),
    }


def threshold(policy, c):
    return policy["params"].get("threshold", c["state_theta_default"])


def schedule_gate(r, name, early):
    if name == "wait_w":
        return r.ready_w
    if name in ("wait_full", "ready_state"):
        return r.ready
    if name == "after_0715":
        return r.minute >= 435
    if name in ("morning_short", "open_only"):
        return early and 420 <= r.minute < 435
    return True


def execute_day(session, c, kw, variant, cost, start, lot, detail=False, apply_gate=False, book=None):
    """No intraday borrowing or reuse of sale proceeds. Split reversal at the same tick."""
    t, p, rows = session.t, session.price, session.events
    rate = cost / 20000.0
    rule = Policy(**{k: v for k, v in kw.items() if k not in ("stop_bps", "take_bps")})
    if book is None:
        book = {}
    q = opening = book.get("lots", 0)
    cash = opening_cash = book.get("cash", start)
    current = book.get("episode")
    if q and (book["lot"] != lot or abs(cash + q * lot * book["mark"] - start) > .001):
        raise ArithmeticError("Overnight cash/quantity discontinuity")
    prior = start - current["initial"] if current else 0.
    fills = []
    trace = []
    episodes = []
    positions = [(0, cash, q)] if q else []
    if current:
        current = dict(current, entry_index=0)
    denied = held = reversals = closes = expired = 0
    moves = np.zeros((3, 3), int)
    counts = {}

    def trade(j, target, record, trigger, act, weight):
        nonlocal cash, q, current, reversals, closes
        price = float(p[j])
        when = int(t[j])
        before = q
        if record is not None:
            rid, submitted = record.event_id, record.decision_ts_ns
        else:
            submitted = book["due"] if trigger == "carry_exit" else session.cutoff
            rid = f"{current['instrument']}:{submitted}:1"
        if not np.isfinite(price) or price <= 0 or when < submitted:
            raise ValueError("Invalid execution")
        net = None
        if before * target < 0:
            reversals += 1
        if before and not target:
            closes += 1
        for after in [0, target] if before * target < 0 else [target]:
            delta = after - q
            if not delta:
                continue
            notional = abs(delta) * price * lot
            fee = rate * notional
            before_leg = cash + q * lot * price
            cash -= delta * lot * price + fee
            equity = cash + after * lot * price
            if q == 0:
                current = {
                    "day": session.day,
                    "entry_ts_ns": when,
                    "entry_index": j,
                    "instrument": record.instrument,
                    "event_id": rid,
                    "initial": before_leg,
                    "side": "long" if after > 0 else "short",
                    "time_bin": BINS[session.bins[j]],
                    "fees": 0.0,
                    "entry_price": price,
                    "regime_id": record.regime_id,
                    "p_down": record.p_down,
                    "p_flat": record.p_flat,
                    "p_up": record.p_up,
                    "mu_bps": record.mu_bps,
                    "history_trades": record.history_trades,
                    "ready": record.ready,
                    "ready_w": record.ready_w,
                    "spread_proxy_bps": record.spread_proxy_bps,
                    "trade_rate": record.trade_rate,
                    "gap_bps": record.gap_bps,
                }
            current["fees"] += fee
            prev = fills[-1]["price"] if fills else book.get("last_fill", price)
            gross_since = (price - prev) * q * lot
            fills.append(
                {
                    "day": session.day,
                    "event_id": rid,
                    "submitted_ts_ns": submitted,
                    "filled_ts_ns": when,
                    "side": "BUY" if delta > 0 else "SELL",
                    "delta_lots": delta,
                    "price": price,
                    "lot_size": lot,
                    "notional": notional,
                    "fee": fee,
                    "price_source": "trade_proxy",
                    "q_before": q,
                    "q_after": after,
                    "equity": equity,
                    "gross": gross_since,
                    "net": gross_since - fee,
                    "exit_rule": session.rule if trigger=="cutoff" else None,
                    "reason": trigger,
                    "action": act,
                }
            )
            if after == 0:
                net = equity - current["initial"]
                episodes.append(
                    current
                    | {
                        "exit_ts_ns": when,
                        "exit_day": session.day,
                        "exit_index": j,
                        "exit_price": price,
                        "duration_sec": (when - current["entry_ts_ns"]) / NS,
                        "net": net,
                        "gross": net + current["fees"],
                        "exit_reason": trigger,
                        "closed": True,
                    }
                )
                current = None
            q = after
        positions.append((j, cash, q))
        rule.filled(before, q, when, weight, net)

    # Diagnostic recovery only. No risk increase or second order at the recovery timestamp.
    blocked_until = -1
    if opening:
        open_ns = clock.cutoff_ns(session.day, "07:00")
        k = int(np.searchsorted(t, open_ns))
        if k < len(t):
            blocked_until = int(t[k])
            trade(k, 0, None, "carry_exit", "CLOSE", 0.0)
            moves[sign(opening) + 1, 1] += 1
            counts[("CLOSE", "filled", "carry_exit")] = 1
            if detail:
                trace.append((fills[-1]["event_id"], session.day, book["due"], opening, 0,
                              "CLOSE", "filled", "carry_exit", 0., 0, 0., False, True,
                              False, np.nan, np.nan, False, -1))
        else:
            blocked_until = session.cutoff
    for r, j in zip(rows, session.j):
        if r.decision_ts_ns <= blocked_until:
            continue
        mark = r.price_observed
        equity = cash + q * lot * mark
        if equity <= 0:
            raise ValueError("Equity exhausted")
        weight = q * lot * mark / equity
        before = q
        timing = schedule_gate(r, variant, session.early)
        allowed = timing and (r.gate_ok or not apply_gate)
        if variant == "consensus":
            allowed = allowed and r.peer_sign != 0 and r.peer_sign == sign(r.p_up - r.p_down)
        barrier = False
        if current:
            move = sign(q) * 10000 * (mark / current["entry_price"] - 1)
            barrier = bool(
                (kw.get("stop_bps") and move <= -kw["stop_bps"])
                or (kw.get("take_bps") and move >= kw["take_bps"])
            )
        # The unmodified Mark 7 predictor has a valid forecast even before full W.
        # Full feature readiness is separately exposed and can veto increases only.
        event = Event(
            r.event_id,
            r.decision_ts_ns,
            r.available_ts_ns,
            r.p_down,
            r.p_flat,
            r.p_up,
            r.mu_bps,
            r.signal_scale,
            True,
            r.seq,
        )
        side_gate = None
        if apply_gate and hasattr(r, "allow_short"):
            side_gate = {-1: (r.allow_short, r.why_short), 1: (r.allow_long, r.why_long)}
        order = rule.decide(
            event,
            q,
            weight,
            gate=allowed,
            side_gate=side_gate,
            forced=barrier,
            cost=cost,
            reason="peer_disagreement"
            if variant == "consensus"
            else r.gate_reason
            if timing
            else "time_or_warmup",
        )
        action = order.action
        reason = "barrier" if barrier else order.reason
        was_denied = order.denied
        result = "unchanged"
        qty = q
        if action not in ("HOLD", "FLAT"):
            target = order.base_target_weight
            if action == "REDUCE":
                qty = sign(q) * floor(abs(q) * abs(target / weight) + 1e-10)
            elif target:
                qty = sign(target) * floor(abs(target) * equity * c["entry_budget"] / (mark * lot))
                if action == "INCREASE" and abs(qty) < abs(q):
                    qty = q
            else:
                qty = 0
            qty = int(qty)
            # Intent and size fixed before consulting the next eligible timestamp.
            if qty == q:
                result = "lot_rounding"
            elif j >= len(t) or t[j] - r.decision_ts_ns > 5 * NS or t[j] >= session.cutoff:
                result = "expired"
                expired += 1
            else:
                newrisk = qty * q < 0 or abs(qty) > abs(q)
                actual = cash + q * lot * p[j]
                if newrisk and (abs(qty) + abs(qty - q) * rate) * lot * p[j] > actual:
                    was_denied = True
                    result = "capacity"
                    reason = "capacity"
                    qty = 0 if q * qty < 0 else q
                if qty != q:
                    trade(int(j), qty, r, reason, action, target if qty else 0.0)
                    result = "filled"
        moves[sign(before) + 1, sign(q) + 1] += 1
        held += action == "HOLD"
        denied += was_denied
        key = (action, result, reason)
        counts[key] = counts.get(key, 0) + 1
        if detail:
            trace.append(
                (
                    r.event_id,
                    session.day,
                    r.decision_ts_ns,
                    before,
                    q,
                    action,
                    result,
                    reason,
                    order.score,
                    order.desired_side,
                    order.base_target_weight,
                    was_denied,
                    order.risk_forced,
                    allowed and not was_denied,
                    mark,
                    equity,
                    r.ready,
                    r.regime_id,
                )
            )
    # A hypothetical trade at a stale last tick must never appear in the ledger.
    if q and session.close >= 0 and blocked_until != session.cutoff:
        before = q
        trade(session.close, 0, None, "cutoff", "CLOSE", 0.0)
        moves[sign(before) + 1, 1] += 1
        counts[("CLOSE", "filled", "cutoff")] = 1
        if detail:
            trace.append(
                (
                    fills[-1]["event_id"],
                    session.day,
                    session.cutoff,
                    before,
                    0,
                    "CLOSE",
                    "filled",
                    "cutoff",
                    0.0,
                    0,
                    0.0,
                    False,
                    True,
                    False,
                    np.nan,
                    np.nan,
                    False,
                    -1,
                )
            )
    # Vectorized mark at every raw trade including between two decision timestamps.
    curve = np.full(len(p), start, dtype=np.float64)
    for k, (i0, bal, lots) in enumerate(positions):
        i1 = positions[k + 1][0] if k + 1 < len(positions) else len(p)
        curve[i0:i1] = bal + lots * lot * p[i0:i1]
    end = curve[-1] if len(curve) else start
    unresolved = bool(q)
    if unresolved and session.rule in (*clock.MODES, "fallback"):
        raise ArithmeticError("Missing mandatory liquidation")
    if unresolved:
        # Open positions have a mark, never a fictional exit.
        mark_ts = int(t[-1]) if len(t) else book["mark_ts"]
        mark = float(p[-1]) if len(p) else book["mark"]
        episodes.append(
            current
            | {
                "mark_ts_ns": mark_ts,
                "exit_ts_ns": None,
                "exit_index": len(t) - 1,
                "mark_price": mark,
                "exit_price": np.nan,
                "duration_sec": (mark_ts - current["entry_ts_ns"]) / NS,
                "net": end - current["initial"],
                "gross": end - current["initial"] + current["fees"],
                "exit_reason": "unresolved_mark",
                "closed": False,
            }
        )
    for ep in episodes:
        j0 = ep.pop("entry_index")
        j1 = ep.pop("exit_index")
        # Exclude fee on the second leg of a reversal from the old episode.
        path = curve[j0:j1] - ep["initial"]
        ep["mae_rub"] = min(ep.get("mae_rub", 0.0), ep["net"], float(path.min(initial=0.0)))
        ep["mfe_rub"] = max(ep.get("mfe_rub", 0.0), ep["net"], float(path.max(initial=0.0)))
        ep["capture"] = ep["net"] / ep["mfe_rub"] if ep["mfe_rub"] else np.nan
    if unresolved:
        current.update(mae_rub=episodes[-1]["mae_rub"], mfe_rub=episodes[-1]["mfe_rub"])
        book.update(lots=q, cash=cash, episode=current, mark=mark, mark_ts=mark_ts,
                    lot=lot, last_fill=fills[-1]["price"] if fills else book["last_fill"],
                    due=session.cutoff if fills else book["due"])
    else:
        book.clear()
    increments = np.diff(curve, prepend=start)
    pnl = np.bincount(session.bins, weights=increments, minlength=len(BINS))
    if (
        abs(sum(x["net"] for x in episodes) - prior - (end - start)) > 0.001
        or abs(pnl.sum() - (end - start)) > 0.001
    ):
        raise ArithmeticError(
            f"Accounting mismatch on {session.day}: nav {end - start} vs episodes {sum(e['net'] for e in episodes)}"
        )
    entries = [e for e in episodes if e["day"] == session.day]
    day = {
        "day": session.day,
        "equity": end,
        "daily_return": end / start - 1,
        "net": end - start,
        "fees": sum(x["fee"] for x in fills),
        "turnover_rub": sum(x["notional"] for x in fills),
        "fills": len(fills),
        "episodes": sum(x["closed"] for x in episodes),
        "held": held,
        "denied": denied,
        "expired": expired,
        "reversals": reversals,
        "closes": closes,
        "events": len(rows),
        "full_ready": sum(x.ready for x in rows),
        "missing": not len(rows),
        "early_observed": session.early,
        "first_side": entries[0]["side"] if entries else None,
        "first_entry_ns": entries[0]["entry_ts_ns"] if entries else None,
        "cutoff_available": session.close >= 0,
        "exit_rule": session.rule,
        "exit_index": session.close,
        "exit_at": pd.Timestamp(session.cutoff,unit="ns",tz=ZONE),
        "exit_tick": pd.Timestamp(int(t[session.close]),unit="ns",tz=ZONE) if session.close>=0 else None,
        "exit_tick_price": float(p[session.close]) if session.close>=0 else None,
        "forced_exit": any(x["reason"]=="cutoff" for x in fills),
        "unresolved": unresolved,
        "opening_lots": opening,
        "opening_cash": opening_cash,
        "final_cash": cash,
        "carry_exit": bool(opening and fills),
        "final_lots": q,
        "raw_ticks": len(t),
        "gate_unavailable": sum(x.gate_reason == "UNAVAILABLE" for x in rows) if apply_gate else 0,
        "morning_net": sum(ep["net"] for ep in entries if ep["time_bin"] == BINS[1])
        if session.early
        else np.nan,
    }
    slots = []
    if detail:
        event_counts = np.bincount(
            np.searchsorted(EDGES, [r.minute for r in rows], side="right"), minlength=len(BINS)
        )
        for i, b in enumerate(BINS):
            slots.append(
                {
                    "day": session.day,
                    "time_bin": b,
                    "mtm_net": pnl[i],
                    "mtm_contribution": pnl[i] / start,
                    "available_events": event_counts[i],
                    "ticks": (session.bins == i).sum(),
                    "morning_observed": session.early,
                }
            )
    if entries:
        day.update(
            {
                f"first_{k}": entries[0][k]
                for k in [
                    "history_trades",
                    "ready",
                    "p_up",
                    "p_flat",
                    "p_down",
                    "mu_bps",
                    "regime_id",
                    "spread_proxy_bps",
                    "gap_bps",
                    "trade_rate",
                    "duration_sec",
                ]
            }
        )
    return day, curve, fills, episodes, trace, slots, moves, counts


TRACE = [
    "event_id",
    "day",
    "decision_ts_ns",
    "q_before",
    "q_after",
    "action",
    "result",
    "reason",
    "score",
    "desired_side",
    "base_target_weight",
    "denied",
    "risk_forced",
    "allow_new_risk",
    "price_observed",
    "equity_at_signal",
    "ready",
    "regime_id",
]


@dataclass
class Replay:
    metrics: dict
    days: pd.DataFrame
    fills: pd.DataFrame
    episodes: pd.DataFrame
    trace: pd.DataFrame
    mtm: pd.DataFrame
    states: np.ndarray
    counts: dict


def run(stream, c, kw, name, cost, lot, detail=False, apply_gate=False, *, policy_by_day=None):
    start = float(c["capital"])
    equity = peak = start
    dd = 0.0
    days = []
    fills = []
    episodes = []
    trace = []
    mtm = []
    states = np.zeros((3, 3), int)
    counts = {}
    book = {}
    pending = []
    for s in stream:
        if days and s.day <= days[-1]["day"]:
            raise ValueError("Repeated or reversed session")
        d, y, f, e, a, b, m, u = execute_day(s, c, policy_by_day[s.day] if policy_by_day is not None else kw,
                                          name, cost, equity, lot, detail, apply_gate, book)
        if len(y):
            high = np.maximum.accumulate(np.maximum(peak, y))
            dd = min(dd, (y / high - 1).min())
            peak = high[-1]
        equity = d["equity"]
        if equity <= 0:
            raise ValueError("Insolvent path")
        days.append(d)
        fills.extend(f)
        episodes.extend(x for x in e if x["closed"])
        pending = [x for x in e if not x["closed"]]
        trace.extend(a)
        mtm.extend(b)
        states += m
        for k, v in u.items():
            counts[k] = counts.get(k, 0) + v
    if not days:
        raise ValueError("Empty session stream")
    episodes.extend(pending)
    residual = ((book["mark"] - book["last_fill"]) * book["lots"] * lot) if book else 0.
    if abs(sum(x["net"] for x in fills) + residual - (equity - start)) > .001:
        raise ArithmeticError("Fill reconciliation failed")
    if abs(sum(x["net"] for x in episodes) - (equity - start)) > .001:
        raise ArithmeticError("Episode reconciliation failed")
    if any(a["final_lots"] != b["opening_lots"] or abs(a["final_cash"] - b["opening_cash"]) > .001
           for a, b in zip(days, days[1:])):
        raise ArithmeticError("Session continuity failed")
    d = pd.DataFrame(days)
    d["first_entry_ns"] = pd.array([x["first_entry_ns"] for x in days], dtype="Int64")
    d["first_entry_msk"] = pd.to_datetime(d.first_entry_ns, unit="ns", utc=True).dt.tz_convert(ZONE)
    closed = [e for e in episodes if e["closed"]]
    net = np.asarray([e["net"] for e in closed])

    def stat(key, method=np.mean):
        a = np.array([e[key] for e in closed])
        a = a[np.isfinite(a)]
        return float(method(a)) if len(a) else np.nan

    loss = -net[net < 0].sum()
    fees = d.fees.sum()
    metrics = dict(
        total_return=equity / start - 1,
        net=equity - start,
        gross=equity - start + fees,
        fees=fees,
        fees_bps_equity=1e4 * fees / start,
        turnover=d.turnover_rub.sum() / start,
        drawdown=dd,
        win_rate=(net > 0).mean() if len(net) else np.nan,
        pf=net[net > 0].sum() / loss if loss else np.nan,
        expectancy=net.mean() if len(net) else np.nan,
        traded_days=(d.fills > 0).sum(),
        observed_days=(~d.missing).sum(),
        calendar_rows=len(d),
        positive_days=(d.daily_return > 0).sum(),
        missing_days=d.missing.sum(),
        unresolved_days=d.unresolved.sum(),
        cutoff_days=d.cutoff_available.sum(),
        fallback_days=int(d.exit_rule.eq("fallback").sum()),
        fallback_exits=int((d.forced_exit & d.exit_rule.eq("fallback")).sum()),
        retrospective_days=int(d.exit_rule.isin(["penultimate","fallback"]).sum()),
        carry_exits=int(d.carry_exit.sum()),
        terminal_lots=int(book.get("lots", 0)),
        eligible_for_selection=bool(d.cutoff_available.all() and not d.missing.any() and not book),
        mean_duration=stat("duration_sec"),
        median_duration=stat("duration_sec", np.median),
        mean_mae=stat("mae_rub"),
        mean_mfe=stat("mfe_rub"),
        mean_capture=stat("capture"),
        **d[
            ["fills", "episodes", "held", "denied", "expired", "reversals", "closes", "gate_unavailable"]
        ]
        .sum()
        .to_dict(),
    )
    episode_frame = pd.DataFrame(episodes)
    if episodes:
        episode_frame["exit_ts_ns"] = pd.array([x["exit_ts_ns"] for x in episodes], dtype="Int64")
    return Replay(
        metrics,
        d,
        pd.DataFrame(fills),
        episode_frame,
        pd.DataFrame(trace, columns=TRACE),
        pd.DataFrame(mtm),
        states,
        counts,
    )
