"""Воспроизведение зафиксированных прогнозов, расчёт пути и независимая сверка."""

from dataclasses import dataclass
from math import isfinite
import numpy as np
import pandas as pd

from src.agents.tradeflow.mark8_policy import Event as TFEvent, Policy
from .mark2_sources import check, clock, m8, NS
from .mark2_target import Signal, sign
from .mark2_portfolio import PaperRisk, Instrument, Limits


@dataclass
class Session:
    day: str
    t: np.ndarray
    p: np.ndarray
    stop: object
    rows: list


@dataclass
class PathResult:
    daily: pd.DataFrame
    fills: pd.DataFrame
    episodes: pd.DataFrame
    decisions: pd.DataFrame
    orders: pd.DataFrame
    exposure: pd.DataFrame


def sessions(block, role, c):
    out = []
    for day in block.a if role == "A" else block.b:
        t, p = block.tape[day]
        check(len(t) > 1, "нет ленты " + day)
        end = clock.plan(day, t, p, c["exit_mode"])
        check(end.index > 0 and end.ts > int(t[0]), "нет цены до закрытия")
        z = block.scores[
            block.scores.session_date.eq(day) & block.scores.decision_ts_ns.lt(end.at)
        ]
        rows = []
        last = 0
        streak = 0
        for r in z.itertuples(index=False):
            ts = int(r.decision_ts_ns)
            e = TFEvent(
                r.event_id,
                ts,
                int(r.available_ts_ns),
                float(r.p_down),
                float(r.p_flat),
                float(r.p_up),
                float(r.mu_bps),
                float(r.signal_scale),
                True,
                int(getattr(r, "seq", 0)),
            )
            d = sign(e.p_up - e.p_down)
            streak = streak + 1 if d == last else 1
            last = d
            rows.append(
                (
                    e,
                    float(r.price_observed),
                    float(r.sigma_clock_bps),
                    bool(r.vol_ready),
                    bool(r.allow_long),
                    bool(r.allow_short),
                    min(1.0, streak / c["persistence_events"]),
                    int(r.W_trades),
                    bool(r.ready),
                )
            )
        out.append(Session(day, t, p, end, rows))
    return out


def mark8_reference(block, c, cost=6, filtered=False):
    """Точный исходный расчёт без нового ограничителя. Только аудит, без передачи команд."""
    g = block.scores[block.scores.period.eq("B")].copy()
    for col, val in dict(
        history_trades=0,
        ready_w=False,
        seq=0,
        regime_id=-1,
        spread_proxy_bps=np.nan,
        gap_bps=np.nan,
        trade_rate=np.nan,
    ).items():
        if col not in g:
            g[col] = val
    gate = None
    if filtered:
        gate = g[
            [
                "event_id",
                "decision_ts_ns",
                "available_ts_ns",
                "H_seconds",
                "allow_short",
                "allow_long",
            ]
        ].copy()
        gate["ready"] = g.vol_ready & g.ready
        gate["allow_new_risk"] = gate.allow_short & gate.allow_long
        gate["why_short"] = gate["why_long"] = gate["reason"] = "by_side"
    cfg = {
        k: c[k] for k in ("capital", "entry_budget", "open_tolerance_sec", "exit_mode")
    }
    stream = m8.sessions(g, block.tape, block.b, cfg, gate)
    return m8.run(
        stream, cfg, block.policy, "unchanged", cost, c["lot"], True, filtered
    )


def stats_on_tape(session, fills, start, lot, end_equity, funding, tariff):
    """Проверка всех денежных проводок и оценка по всем тикам, включая начало дня."""
    end = session.stop.index + 1
    t, p = session.t[:end], session.p[:end]
    # Считаем отдельно от Ledger по ценам сделок и дельтам из журнала.
    money = start
    q = 0
    last = 0
    fees = 0.0
    volume = 0.0
    peak = start
    low = 0.0
    gross = 0.0
    risk_time = 0.0
    used = 0.0
    last_ts = int(t[0])
    accrued = 0.0

    def mark(i, j):
        nonlocal peak, low, gross
        if j <= i:
            return
        if not q:
            peak = max(peak, money - accrued)
            low = min(low, (money - accrued) / peak - 1)
            return
        val = q * lot * p[i:j]
        curve = money + val - accrued
        check(curve.min() > 0, "капитал исчерпан")
        high = np.maximum.accumulate(np.maximum(peak, curve))
        low = min(low, float((curve / high - 1).min()))
        peak = float(high[-1])
        gross = max(gross, float(np.max(np.abs(val) / curve)))

    for f in fills:
        ts = f["filled_ts_ns"]
        j = f["tick_index"]
        check(
            last <= j < end
            and int(t[j]) == ts
            and float(p[j]) == f["price"]
            and f["submitted_ts_ns"] < ts,
            "цена или время исполнения",
        )
        mark(last, j + 1)
        if q:
            risk_time += (ts - last_ts) / NS
            used += (ts - last_ts) / NS * abs(q) * lot * f["price"] / start
        last = j
        last_ts = ts
        cash_flow = f["delta_lots"] * lot * f["price"]
        fee = abs(cash_flow) * tariff / 20000
        q += f["delta_lots"]
        fees += fee
        volume += abs(cash_flow)
        money -= cash_flow + fee
        accrued = f["day_funding"]
        check(
            abs(fee - f["fee"]) < 1e-6
            and f["after"] == q
            and abs(money - accrued - f["cash_after"]) < 0.005
            and abs(money - accrued + q * lot * f["price"] - f["equity"]) < 0.005,
            "проверка исполнения",
        )
        check(f["equity"] > 0, "отрицательный капитал")
        gross = max(gross, abs(q) * lot * f["price"] / f["equity"])
        low = min(low, f["equity"] / peak - 1)
        peak = max(peak, f["equity"])
    mark(last, end)
    diff = money - funding - end_equity
    check(not q and abs(diff) < 0.005, "сверка дня")
    return dict(
        intraday_dd=low,
        peak_x=gross,
        seconds_exposed=risk_time,
        mean_exposure=used / max(1.0, (int(t[-1]) - int(t[0])) / NS),
        fees=fees,
        turnover=volume,
        reconciliation=diff,
    )


def replay(
    block, stream, c, rule, tariff, filtered, *, detail=False, skip_override=None
):
    k = block.symbol
    lot = c["lot"]
    check(stream, "пустой календарь")
    limits = Limits(**(c["limits"] | dict(roundtrip_bps=tariff)))
    account = PaperRisk(
        c["capital"],
        {k: Instrument(lot, c["sector"], c["short"])},
        limits,
        {k: c["budget"]},
        rule,
        filtered,
    )
    b = account.book
    horizon = block.policy["h"]
    params = {
        key: v for key, v in block.policy.items() if key not in ("stop_bps", "take_bps")
    }
    lag = int(c["delay_ms"] * 1e6)
    ttl = int(limits.entry_wait_s * NS)
    check(lag >= 0 and lag < ttl, "задержка")
    daily = []
    trace = []
    states = []
    for session in stream:
        t, p, stop, day = session.t, session.p, session.stop, session.day
        strategy = Policy(**params)
        start = b.equity
        fund = b.funding
        nf = len(b.fills)
        ne = len(b.episodes)
        entry = None
        last_s = None
        tracking = 0.0
        targets = 0
        adjustments = 0
        fractions = 0
        blocked = 0
        changes = 0
        hold = 0
        earliest = int(t[0])
        account.advance(earliest, day, {k: float(p[0])})
        close_at = int(t[t.searchsorted(stop.at, "left") - 1])
        if close_at >= stop.ts:
            raise ValueError("нет тика для таймера")

        def fill_at(j):
            nonlocal entry
            o = b.pending[k]
            q = b.qty[k]
            price = float(p[j])
            when = int(t[j])
            account.advance(when, day, {k: price})
            if o.entry and (
                o.order_id in account.canceling
                or not b.feasible()
                or b.kill
                or b.liquidate
            ):
                account.cancelled(k, o.order_id, retry=False)
                return
            account.fill(
                k, o.order_id, o.order_id + "/1", abs(account.working(k)), price
            )
            f = b.fills[-1]
            f.update(tick_index=int(j), day_funding=b.funding - fund)
            after = b.qty[k]
            if not q:
                entry = price
            if not after:
                entry = None
            realized = b.episodes[-1]["net_pnl"] if not after else None
            intended = last_s.u if last_s and last_s.u is not None else 0.0
            strategy.filled(q, after, when, intended if after else 0.0, realized)

        def drain(until):
            # Вторая часть разворота возможна только после исполнения первой.
            while k in b.pending:
                o = b.pending[k]
                due = o.event.ts + lag
                j = int(t.searchsorted(due, "right"))
                deadline = min(o.event.decision_ts_ns + ttl, stop.at - 1)
                if j >= len(t) or int(t[j]) > deadline:
                    if until < deadline:
                        return
                    if b.now < deadline:
                        account.advance(deadline, day, {})
                    account.cancelled(k, o.order_id, retry=False)
                    if o.event.risk_forced or (not o.entry and not o.target_lots):
                        b.liquidate.add(k)
                    return
                if int(t[j]) > until:
                    return
                fill_at(j)

        for (
            e,
            mark,
            sigma,
            ready,
            long_ok,
            short_ok,
            persist,
            window,
            tf_ready,
        ) in session.rows:
            ts = e.decision_ts_ns
            if ts >= close_at:
                break
            if b.pending:
                drain(ts)
            q = b.qty[k]
            # В пустой книге HOLD не порождает ни приказа, ни резерва.
            if q or b.pending:
                account.advance(ts, day, {k: mark})
            eq = b.equity
            w = q * lot * mark / eq / c["budget"]
            move = sign(q) * 10000 * (mark / entry - 1) if entry else 0.0
            barrier = bool(
                q
                and (
                    (block.policy.get("stop_bps") and move <= -block.policy["stop_bps"])
                    or (
                        block.policy.get("take_bps")
                        and move >= block.policy["take_bps"]
                    )
                )
            )
            forced = barrier or k in b.liquidate or bool(b.kill)
            intent = strategy.decide(e, q, w, forced=forced, cost=c["selection_cost"])
            u = intent.base_target_weight
            neutral = intent.action == "HOLD" or (
                intent.action == "FLAT" and not q and not b.pending
            )
            if neutral and not b.pending:
                hold += 1
                if detail:
                    trace.append(
                        (
                            day,
                            ts,
                            e.event_id,
                            intent.action,
                            u,
                            q,
                            q,
                            q,
                            0,
                            0,
                            intent.reason,
                            eq,
                            b.cash,
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                            0.0,
                            None,
                            w * c["budget"],
                            0.0,
                        )
                    )
                continue
            if b.now != ts or b.prices[k] != mark:
                account.advance(ts, day, {k: mark})
            # Одна модель времени для всех правил. Никаких будущих цен в цели.
            s = Signal(
                e.event_id,
                k,
                ts,
                e.available_ts_ns,
                ts + ttl,
                horizon,
                intent.action,
                u,
                run_id=block.run,
                model_id=block.model,
                parent_id=e.event_id,
                seq=e.seq,
                fold_id=str(block.index),
                window=window,
                p_up=e.p_up,
                p_flat=e.p_flat,
                p_down=e.p_down,
                mu_bps=e.mu_bps,
                sigma_bps=sigma if isfinite(sigma) else None,
                vol_ready=ready,
                vol_available_ns=ts,
                vol_until_ns=ts + ttl,
                vol_horizon_s=horizon,
                vol_model_id=block.evidence["vol_id"],
                allow_long=long_ok and tf_ready,
                allow_short=short_ok and tf_ready,
                forced=forced,
                time_left_s=(stop.at - ts) / NS,
                slippage_bps=c["slippage_bps"],
                half_spread_bps=c["half_spread_bps"],
                persistence=persist,
                net_mu=c["net_mu"],
            )
            last_s = s
            saved = account.rule
            if e.event_id == skip_override:
                from dataclasses import replace

                account.rule = replace(saved, kind="H1")
            d = account.batch([s])[0]
            account.rule = saved
            if d.reason == "wait_cancel":
                # Имитация синхронного окончательного ответа на запрос отмены
                account.cancelled(k, b.pending[k].order_id)
            if u is not None:
                targets += 1
                fractions += int(0 < abs(u) < 1)
                adjustments += int(q * u > 0 and q != d.desired_lots)
                tracking += abs(u * c["budget"] - d.w_allowed)
                changes += int(q != d.desired_lots)
            blocked += int(d.reason.startswith("vol_"))
            if detail:
                trace.append(
                    (
                        day,
                        ts,
                        s.event_id,
                        s.action,
                        u,
                        q,
                        d.desired_lots,
                        d.target_lots,
                        d.working_lots,
                        d.delta_lots,
                        d.reason,
                        d.equity,
                        d.cash,
                        d.reserved_gross,
                        d.reserved_cost,
                        d.width,
                        d.step,
                        d.one_way,
                        d.order_id,
                        d.w_allowed,
                        d.budget,
                    )
                )
        if b.pending:
            drain(close_at)
        if b.pending:
            account.cancelled(k, b.pending[k].order_id, retry=False)
        account.advance(
            close_at, day, {k: float(p[t.searchsorted(close_at, "right") - 1])}
        )
        if b.qty[k]:
            d = account.cutoff()[0]
            if detail:
                trace.append(
                    (
                        day,
                        close_at,
                        d.event_id,
                        "CLOSE",
                        0.0,
                        b.qty[k],
                        0,
                        0,
                        0,
                        d.delta_lots,
                        "cutoff",
                        b.equity,
                        b.cash,
                        d.reserved_gross,
                        d.reserved_cost,
                        0.0,
                        1.0,
                        0.0,
                        d.order_id,
                        0.0,
                        d.budget,
                    )
                )
            check(
                stop.ts > close_at + lag, "недостаточно времени для исполнения выхода"
            )
            fill_at(stop.index)
        else:
            account.advance(int(stop.ts), day, {k: float(stop.price)})
        final = account.finish()
        end = b.equity
        ep = b.episodes[ne:]
        path = stats_on_tape(
            session, b.fills[nf:], start, lot, end, b.funding - fund, tariff
        )
        check(abs(sum(a["net_pnl"] for a in ep) - (end - start)) < 0.005, "эпизоды")
        check(path["peak_x"] <= 3.5 + 1e-10, "нарушение абсолютного плеча")
        daily.append(
            dict(
                day=day,
                fold=block.index,
                start=start,
                equity=end,
                net=end - start,
                r=end / start - 1,
                funding=b.funding - fund,
                fills=len(b.fills) - nf,
                positions=len(ep),
                wins=sum(x["net_pnl"] > 0 for x in ep),
                hold=hold,
                targets=targets,
                changes=changes,
                adjustments=adjustments,
                fractional=fractions,
                filter_veto=blocked,
                tracking=tracking,
                final_lots=final["lots"][k],
                working=final["working"][k],
                active_orders=len(final["active_orders"]),
                cutoff=stop.rule,
                **path,
            )
        )
        if detail:
            states.append(
                dict(
                    day=day,
                    ts_ns=int(stop.ts),
                    cash=b.cash,
                    equity=b.equity,
                    filled=b.qty[k],
                    pending=account.working(k),
                    active_orders=len(b.pending),
                    difference=path["reconciliation"],
                )
            )
    decisions = pd.DataFrame(
        trace,
        columns="day ts_ns event_id action u filled_lots desired_lots target_lots working_lots delta_lots reason equity cash reserved_gross reserved_cost width step one_way order_id w_allowed budget".split(),
    )
    if detail:
        decisions["w_requested"] = decisions.u * c["budget"]
        decisions["budget"] = decisions.equity * c["budget"]
        decisions["portfolio_before"] = (
            decisions.filled_lots
            * lot
            * decisions.event_id.map(block.scores.set_index("event_id").price_observed)
            / decisions.equity
        )
        decisions["instrument"] = k
        decisions["model_id"] = block.model
        decisions["run_id"] = block.run
        decisions["cost_source"] = "fixed" if c["half_spread_bps"] is None else "quoted"
        decisions["fee_bps"] = tariff / 2
        decisions["order_id"] = decisions.order_id.astype("string")
    return PathResult(
        pd.DataFrame(daily),
        pd.DataFrame(b.fills),
        pd.DataFrame(b.episodes),
        decisions,
        pd.DataFrame(account.actions),
        pd.DataFrame(states),
    )
