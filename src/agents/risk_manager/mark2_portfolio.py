"""Одна книга для истории и PAPER. Только локальные команды, без сетевого транспорта."""

from dataclasses import dataclass, asdict, replace
from math import isfinite
import json
from .contracts import Event, Instrument, Limits, Order
from .ledger import Ledger
from .mark2_target import Signal, Rule, SCHEMA, NS, delta_lots, propose, sign


@dataclass(frozen=True)
class RiskDecision:
    event_id: str
    instrument: str
    session_date: str
    ts_ns: int
    action: str
    u: float | None
    budget: float
    w_requested: float | None
    w_allowed: float
    target_lots: int
    desired_lots: int
    filled_lots: int
    working_lots: int
    delta_lots: int
    reason: str
    order_id: str | None
    reserved_gross: float
    reserved_cost: float
    gross_cap: float
    width: float
    step: float
    one_way: float
    equity: float
    cash: float
    model_id: str
    run_id: str
    parent_id: str
    seq: int
    schema_version: str = SCHEMA


@dataclass(frozen=True)
class Ticket(Order):
    number: int

    @property
    def order_id(self):
        return f"{self.event.instrument}/{self.event.event_id}/{self.number}"


class PaperRisk:
    """advance → сообщения об исполнениях → batch → подтверждения. Без брокера."""

    def __init__(
        self, capital, instruments, limits, budgets, rule=Rule(), filtered=False
    ):
        if (
            set(budgets) != set(instruments)
            or any(not isfinite(x) or x <= 0 for x in budgets.values())
            or sum(budgets.values()) > 1 + 1e-12
        ):
            raise ValueError("проверьте бюджеты тикеров")
        self.book = Ledger(capital, instruments, limits)
        self.budgets = dict(budgets)
        self.rule = rule
        self.filtered = filtered
        self.seen = {}
        self.receipts = {}
        self.canceling = set()
        self.closed = set()
        self.plans = {}
        self.actions = []
        self.number = 0
        self.decisions = []
        self.ready = True
        self.blocked = set()
        self.end = set()

    def advance(self, ts, day, marks):
        b = self.book
        if b.day is not None and b.day != day:
            self.finish()
            self.end.clear()
        b.advance(ts, day, marks)
        for k, o in list(b.pending.items()):
            if o.entry and (
                b.kill
                or b.liquidate
                or not b.feasible()
                or k not in self.plans
                or ts > self.plans[k][0].until_ns
            ):
                self.request_cancel(k, "expired_or_limit")
                self.plans.pop(k, None)

    def working(self, k):
        b = self.book
        return b.pending[k].target_lots - b.qty[k] if k in b.pending else 0

    def _log(self, o, status, reason=""):
        b = self.book
        k = o.event.instrument
        self.actions.append(
            dict(
                ts_ns=b.now,
                event_id=o.event.event_id,
                order_id=o.order_id,
                instrument=k,
                status=status,
                reason=reason,
                target_lots=o.target_lots,
                working_lots=self.working(k),
                filled_lots=b.qty[k],
                cash=b.cash,
                equity=b.equity,
                session_date=b.day,
                reference=o.reference,
            )
        )

    def request_cancel(self, k, reason="cancel"):
        o = self.book.pending.get(k)
        if o and o.order_id not in self.canceling:
            self.canceling.add(o.order_id)
            self._log(o, "cancel_requested", reason)

    def _safe(self, s, k, target):
        b = self.book
        q = b.qty[k]
        if q * target < 0:
            return 0, "reverse_close"
        if abs(target) <= abs(q):
            return target, None
        if b.kill or b.liquidate or k in self.end:
            return q, "force"
        if k in self.blocked or not self.ready:
            return q, "reconciliation"
        if not s.price_fresh or b.observed.get(k) != b.now or k in b.unavailable:
            return q, "stale_mark"
        if s.time_left_s <= max(self.rule.guard_s, s.horizon_s) + (
            (b.now - s.decision_ns) / NS
        ):
            return q, "exit_near"
        if b.now > s.until_ns or b.now - s.decision_ns > b.limits.entry_wait_s * NS:
            return q, "expired"
        if target < 0 and not b.spec[k].short:
            return q, "short_limit"
        if self.filtered:
            if not s.ready_vol(b.now):
                return q, "vol_unavailable"
            if not (s.allow_long if target > 0 else s.allow_short):
                return q, "vol_veto"
        return target, None

    def _ticket(self, s, k, target, q):
        b = self.book
        entry = abs(target) > abs(q)
        e = Event(
            s.event_id,
            k,
            s.decision_ns,
            b.now,
            b.day,
            b.prices[k],
            s.action,
            desired_side=sign(s.target() or 0)
            if s.action != "REVERSE"
            else sign(s.u or s.desired_side),
            allow_new_risk=entry,
            risk_forced=s.forced,
            reduce_lots=max(1, abs(q - target)) if s.action == "REDUCE" else None,
            H_seconds=s.horizon_s,
            fold_id=s.fold_id,
        )
        return Ticket(
            e,
            target,
            "reverse_close" if q and not target and s.action == "REVERSE" else s.action,
            entry,
            b.prices[k],
            self.number + 1,
        )

    def _limit(self, s, k, q, t):
        b = self.book
        if abs(t) <= abs(q):
            return t

        # Используется тот же расчёт обеспечения, что при окончательном резервировании.
        def fits(n):
            b.pending[k] = self._ticket(s, k, sign(t) * n, q)
            try:
                return b.feasible(admission=True)
            finally:
                del b.pending[k]

        if fits(abs(t)):
            return t
        lo, hi = abs(q), abs(t)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        return sign(t) * lo

    def _place(self, s, final, why, width, step, cost, desired):
        b = self.book
        k = s.instrument
        q = b.qty[k]
        w = self.working(k)
        o = b.pending.get(k)
        t, veto = self._safe(s, k, final)
        if veto:
            why = veto
        delta = delta_lots(t, q, w)
        issued = None
        if o:
            # Один активный остаток на инструмент. Даже совместимый, но меньший,
            # дополняется только после подтверждения. Пока отмена в пути, резерв остаётся.
            if delta or o.order_id in self.canceling:
                self.request_cancel(k, "replace")
                why = "wait_cancel"
            else:
                why = "covered"
        elif not delta:
            if t == final:
                self.plans.pop(k, None)
        elif k in b.unavailable or b.observed.get(k) != b.now:
            why = "no_price"
            if s.forced or t == 0:
                b.liquidate.add(k)
        else:
            allowed = self._limit(s, k, q, t)
            if allowed != t:
                why = "capacity"
            t = allowed
            if t != q:
                ticket = self._ticket(s, k, t, q)
                if b.reserve(ticket):
                    issued = ticket.order_id
                    self.number += 1
                    self._log(ticket, "sent", why)
                else:
                    t = q
                    why = "blocked"
            if t == q:
                self.plans.pop(k, None)
        snap = b.snapshot()
        eq = b.equity
        unit = b.spec[k].lot * b.prices.get(k, 0.0) / eq if eq > 0 else 0.0
        budget = eq * self.budgets[k]
        u = s.target()
        d = RiskDecision(
            s.event_id,
            k,
            b.day,
            b.now,
            s.action,
            u,
            budget,
            None if u is None else u * self.budgets[k],
            t * unit,
            t,
            desired,
            q,
            w,
            delta_lots(t, q, w),
            why,
            issued,
            snap["reserved_gross"],
            snap["reserved_cost"],
            b.limits.gross_cap,
            width,
            step,
            cost,
            eq,
            b.cash,
            s.model_id,
            s.run_id,
            s.parent_id,
            s.seq,
        )
        self.decisions.append(d)
        return d

    def batch(self, signals):
        """Снимок общий, сначала сокращения. Разрешение на увеличение только после резервов."""
        b = self.book
        signals = list(signals)
        if len({s.instrument for s in signals}) != len(signals):
            raise ValueError("сначала разделите последовательности одного тикера")
        jobs = []
        for s in signals:
            k = s.instrument
            if k not in b.spec or max(s.decision_ns, s.available_ns) > b.now:
                raise ValueError("future or unknown")
            key = (k, s.event_id)
            if key in self.seen:
                if self.seen[key] != s:
                    self.blocked.add(k)
                    raise ValueError("конфликт повтора")
                continue
            self.seen[key] = s
            q = b.qty[k]
            if b.kill or k in b.liquidate or k in self.end:
                s = replace(s, action="CLOSE", u=0.0, forced=True)
            elif (
                b.now > s.until_ns
                and not s.forced
                and s.action not in ("CLOSE", "FLAT")
            ):
                self._place(
                    replace(s, action="HOLD", u=None), q, "expired", 0.0, 1.0, 0.0, q
                ) if not self.working(k) else None
                continue
            if k not in b.prices or b.equity <= 0:
                target = 0 if s.forced or s.action == "CLOSE" else q
                self._place(s, target, "no_price", 0.0, 1.0, 0.0, target)
                continue
            unit = b.spec[k].lot * b.prices[k] / b.equity
            x = propose(
                s,
                self.rule,
                q,
                unit,
                self.budgets[k],
                b.limits.fee,
                b.now,
                b.initial / b.equity,
                min(b.limits.instrument_share, b.limits.sector_share)
                * b.limits.gross_cap
                * (1 - b.limits.headroom),
            )
            jobs.append(
                (
                    abs(x.desired) > abs(q) and x.desired * q >= 0,
                    b.spec[k].rank,
                    k,
                    s,
                    x,
                )
            )
        result = []
        for _, _, k, s, x in sorted(jobs):
            self.plans[k] = (s, x.desired)
            result.append(
                self._place(s, x.desired, x.why, x.width, x.step, x.one_way, x.raw)
            )
        return result

    def _resume(self, k):
        b = self.book
        if k not in self.plans:
            return None
        s, goal = self.plans[k]
        if b.kill or k in b.liquidate or k in self.end:
            s = replace(s, action="CLOSE", u=0.0, forced=True)
            goal = 0
        if b.now > s.until_ns and not s.forced and goal:
            self.plans.pop(k, None)
            return None
        self.plans[k] = (s, goal)
        return self._place(s, goal, "resume", 0.0, 1.0, b.limits.fee, goal)

    def cancelled(self, k, order_id, *, retry=True):
        if order_id in self.closed:
            return None
        b = self.book
        o = b.pending.get(k)
        if not o or o.order_id != order_id:
            raise ValueError("unknown cancellation")
        b.cancel(o)
        self.closed.add(order_id)
        self.canceling.discard(order_id)
        self._log(o, "cancelled" if retry else "rejected")
        if not retry:
            self.plans.pop(k, None)
            return None
        return self._resume(k)

    def fill(self, k, order_id, execution_id, lots, price):
        """Подтверждение после advance. Опоздавшая сделка до ответа на отмену обязательна."""
        b = self.book
        stamp = (k, order_id, lots, price)
        if execution_id in self.receipts:
            if self.receipts[execution_id] != stamp:
                self.blocked.add(k)
                raise ValueError("конфликт исполнения")
            return None
        o = b.pending.get(k)
        if not o or o.order_id != order_id:
            self.blocked.add(k)
            raise ValueError("неизвестное исполнение, требуется сверка")
        if b.now <= o.event.ts:
            raise ValueError("исполнение должно быть позже заявки")
        before_cash = b.cash
        b.confirm(o, price, lots, reported=True)
        self.receipts[execution_id] = stamp
        b.fills[-1].update(
            execution_id=execution_id,
            cash_before=before_cash,
            cash_after=b.cash,
            working_lots=self.working(k),
        )
        if k in b.pending:
            self._log(o, "partial")
            return None
        self.closed.add(order_id)
        cancel = order_id in self.canceling
        self.canceling.discard(order_id)
        self._log(o, "filled")
        if k in self.plans:
            s, goal = self.plans[k]
            if cancel or (not b.qty[k] and goal and o.event.action == "REVERSE"):
                return self._resume(k)
            self.plans.pop(k, None)
        return None

    def cutoff(self, keys=None):
        b = self.book
        keys = list(b.spec if keys is None else keys)
        self.end.update(keys)
        return self.batch(
            Signal(
                f"end/{k}/{b.now}", k, b.now, b.now, b.now, 1, "CLOSE", 0.0, forced=True
            )
            for k in keys
        )

    def finish(self):
        b = self.book
        state = dict(
            day=b.day,
            lots=dict(b.qty),
            working={s: self.working(s) for s in b.spec},
            active_orders=[o.order_id for o in b.pending.values()],
            equity=b.equity,
            cash=b.cash,
        )
        if (
            any(b.qty.values())
            or b.pending
            or self.canceling
            or self.blocked
            or not self.ready
        ):
            raise RuntimeError(f"остаток или нет сверки: {state}")
        return state

    def checkpoint(self):
        b = self.book
        ledger = {
            k: v for k, v in vars(b).items() if k not in ("pending", "spec", "limits")
        }
        return json.dumps(
            dict(
                schema=SCHEMA,
                ledger=ledger,
                spec={k: asdict(v) for k, v in b.spec.items()},
                limits=asdict(b.limits),
                budgets=self.budgets,
                rule=asdict(self.rule),
                filtered=self.filtered,
                pending={k: asdict(v) for k, v in b.pending.items()},
                seen=[asdict(x) for x in self.seen.values()],
                plans={k: [asdict(s), q] for k, (s, q) in self.plans.items()},
                receipts=self.receipts,
                closed=self.closed,
                canceling=self.canceling,
                blocked=self.blocked,
                end=self.end,
                number=self.number,
                actions=self.actions,
                decisions=[asdict(d) for d in self.decisions],
            ),
            default=lambda x: sorted(x) if isinstance(x, set) else x.item(),
            allow_nan=False,
        )

    @classmethod
    def restore(cls, data):
        d = json.loads(data)
        if d["schema"] != SCHEMA:
            raise ValueError("version")
        a = cls(
            d["ledger"]["initial"],
            {k: Instrument(**v) for k, v in d["spec"].items()},
            Limits(**d["limits"]),
            d["budgets"],
            Rule(**d["rule"]),
            d["filtered"],
        )
        a.book.__dict__.update(d["ledger"])
        for k in ("used", "liquidate", "unavailable"):
            setattr(a.book, k, set(getattr(a.book, k)))
        for k, v in d["pending"].items():
            v["event"] = Event(**v["event"])
            a.book.pending[k] = Ticket(**v)
        a.plans = {k: (Signal(**v), q) for k, (v, q) in d["plans"].items()}
        a.seen = {(v["instrument"], v["event_id"]): Signal(**v) for v in d["seen"]}
        a.receipts = {k: tuple(v) for k, v in d["receipts"].items()}
        for k in ("closed", "canceling", "blocked", "end"):
            setattr(a, k, set(d[k]))
        a.number = d["number"]
        a.actions = d["actions"]
        a.decisions = [RiskDecision(**v) for v in d["decisions"]]
        a.ready = False
        return a

    def reconcile(self, cash, lots, orders, executions):
        b = self.book
        expected = {o.order_id: self.working(k) for k, o in b.pending.items()}
        self.ready = (
            abs(cash - b.cash) < 0.005
            and lots == b.qty
            and expected == orders
            and set(executions) == set(self.receipts)
        )
        if not self.ready:
            raise ValueError("сверка не пройдена")
        self.blocked.clear()
