"""Single-writer two-phase allocation. No broker adapter or I/O."""

from math import floor, isfinite
from .contracts import OPEN, Order
from .ledger import Ledger


class Allocator:
    def __init__(self, capital, instruments, limits, mode="static"):
        if mode not in ("static", "first", "joint"):
            raise ValueError("unknown mode")
        self.book = Ledger(capital, instruments, limits)
        self.mode = mode
        self.seen = set()
        self.rejected = []
        self.requests = []
        self.cancellations = []
        self._batch = None

    def deny(self, e, reason, denied=0.0, leg="open", partial=False):
        self.rejected.append(
            dict(
                event_id=e.event_id,
                instrument=e.instrument,
                session_date=e.session_date,
                fold_id=e.fold_id,
                ts_ns=e.ts,
                reason=reason,
                denied_rub=denied,
                leg=leg,
                partial=partial,
            )
        )

    def begin(self, events):
        """Mark once and reserve reductions only. Pending cancels are explicit."""
        b = self.book
        if self._batch is not None:
            raise ValueError("finish prior batch")
        if (
            not events
            or len({(e.ts, e.session_date) for e in events}) != 1
            or len({e.instrument for e in events}) != len(events)
        ):
            raise ValueError("one simultaneous event per instrument")
        ids = {e.event_id for e in events}
        if len(ids) != len(events) or self.seen.intersection(ids):
            raise ValueError("duplicate event")
        if any(e.instrument not in b.spec for e in events):
            raise ValueError("unknown instrument")
        b.advance(
            events[0].ts,
            events[0].session_date,
            {e.instrument: e.price_observed for e in events},
        )
        self.seen.update(ids)
        self.pre_equity = b.equity
        self.pre_gross = b.gross
        self.pre_pressure = bool(b.liquidate)
        self._batch = []
        exits = []
        self.cancel_requested = []
        self.volume = {}
        by_symbol = {e.instrument: e for e in events}
        for s, o in b.pending.items():
            e = by_symbol.get(s)
            if o.entry and (
                b.kill
                or b.liquidate
                or not b.feasible()
                or b.now - o.event.decision_ts_ns > b.limits.entry_wait_s * 1e9
                or (
                    e
                    and (
                        e.risk_forced
                        or e.action in {"CLOSE", "FLAT", "REVERSE", "REDUCE"}
                    )
                )
            ):
                self.cancel_requested.append(o)
        for e in sorted(
            events,
            key=lambda e: (
                not (e.risk_forced or e.instrument in b.liquidate),
                e.instrument,
            ),
        ):
            s = e.instrument
            q = b.qty[s]
            force = e.risk_forced or s in b.liquidate or bool(b.kill)
            if e.risk_forced and q:
                b.liquidate.add(s)
            if s in b.pending:
                if q and (force or e.action in {"CLOSE", "FLAT", "REVERSE"}):
                    b.liquidate.add(s)
                if e.action != "HOLD" or force:
                    self.deny(e, "pending", leg="pending")
                continue
            self.volume[s] = (
                None
                if e.volume_lots is None
                else floor(e.volume_lots * b.limits.participation)
            )
            action = e.action
            if not force and action == "HOLD":
                continue
            reverse = action == "REVERSE"
            if reverse and q * e.desired_side > 0 and not force:
                self.deny(e, "same_side_reverse")
                continue
            if q and (force or reverse or action in ("CLOSE", "FLAT", "REDUCE")):
                n = abs(q)
                if action == "REDUCE" and not force:
                    n = min(n, e.reduce_lots)
                if e.price_observed is None:
                    b.liquidate.add(s)
                    self.deny(e, "unresolved_price", leg="exit")
                    continue
                if self.volume[s] is not None:
                    actual = min(n, self.volume[s])
                    self.volume[s] -= actual
                    if actual < n:
                        if force or action != "REDUCE":
                            b.liquidate.add(s)
                        self.deny(e, "exit_volume", leg="exit", partial=bool(actual))
                    n = actual
                if n:
                    reason = (
                        (b.kill or ("risk_forced" if e.risk_forced else "hard_limit"))
                        if force
                        else action
                    )
                    o = Order(
                        e, q - (n if q > 0 else -n), reason, False, e.price_observed
                    )
                    b.reserve(o)
                    exits.append(o)
            if action in OPEN or reverse or action == "INCREASE":
                side = OPEN.get(action, e.desired_side)
                if action == "INCREASE" and q:
                    side = 1 if q > 0 else -1
                if force or self.pre_pressure:
                    self.deny(e, b.kill or "forced_exit")
                elif not e.allow_new_risk:
                    self.deny(e, "gate")
                elif e.price_observed is None:
                    self.deny(e, "no_price")
                elif side < 0 and not b.spec[s].short:
                    self.deny(e, "no_borrow")
                elif e.ts - e.decision_ts_ns > b.limits.entry_wait_s * 1e9:
                    self.deny(e, "late")
                elif (action in OPEN and q) or (
                    action == "INCREASE" and (not q or e.desired_side not in (0, side))
                ):
                    self.deny(e, "position_conflict")
                else:
                    self._batch.append((e, side))
        return exits

    def entries(self, sizer=None):
        """Sizer(event, side, max_equity_weight) -> (weight, diagnostics)."""
        b = self.book
        c = b.limits
        if self._batch is None:
            raise ValueError("call begin first")
        batch, self._batch = self._batch, None
        requests = []
        for e, side in batch:
            s = e.instrument
            if s in b.pending or (e.action == "REVERSE" and b.qty[s]):
                self.deny(e, "exit_not_filled")
                continue
            if (
                b.kill
                or b.liquidate
                or b.equity <= 0
                or any(b.qty[t] for t in b.unavailable)
            ):
                self.deny(e, b.kill or "risk_block")
                continue
            budget = c.gross_cap * (1 - c.headroom)
            if self.mode == "static":
                budget *= min(1.0, b.initial / b.equity) / len(b.spec)
            else:
                budget *= c.instrument_share
            weight, info = sizer(e, side, budget) if sizer else (budget, {})
            if not isfinite(weight) or not 0 <= weight <= budget:
                raise ValueError("size outside budget")
            want = max(0.0, b.equity * weight - abs(b.value(s)))
            requests.append((e, side, want, info | dict(weight=weight)))
        orders = []
        ratio = 1.0
        if self.mode == "joint" and requests:
            values, cost = b.exposure()
            free = (b.equity - cost) * c.gross_cap * (1 - c.headroom) - sum(
                x
                * (
                    c.short_collateral
                    if (
                        b.pending[t].target_lots
                        if t in b.pending and b.pending[t].entry
                        else b.qty[t]
                    )
                    < 0
                    else 1.0
                )
                for t, x in values.items()
            )
            total = sum(
                w * (c.short_collateral if side < 0 else 1.0)
                for _, side, w, _ in requests
            )
            if total:
                ratio = min(1.0, max(0.0, free / total))
            # Same-sector requests also share the remaining sector allowance.
            ratios = {}
            for event, _, _, _ in requests:
                sector = b.spec[event.instrument].sector
                already = sum(
                    v for s, v in values.items() if b.spec[s].sector == sector
                )
                need = sum(
                    w
                    for e, _, w, _ in requests
                    if b.spec[e.instrument].sector == sector
                )
                room = (b.equity - cost) * c.gross_cap * (
                    1 - c.headroom
                ) * c.sector_share - already
                ratios[sector] = min(ratio, max(0.0, room / need)) if need else 0.0
        for e, side, want, info in sorted(
            requests,
            key=lambda x: (
                x[0].decision_ts_ns,
                b.spec[x[0].instrument].rank,
                x[0].instrument,
            ),
        ):
            s = e.instrument
            lot = b.spec[s].lot * e.price_observed
            scale = ratios[b.spec[s].sector] if self.mode == "joint" else ratio
            n = floor(want * scale / lot)
            v = self.volume[s]
            if v is not None:
                n = min(n, v)

            # Monotone search includes all outstanding reservations, costs and sector limits.
            def order(k):
                return Order(e, b.qty[s] + side * k, e.action, True, e.price_observed)

            def fits(k):
                b.pending[s] = order(k)
                try:
                    return b.feasible(admission=True)
                finally:
                    del b.pending[s]

            if n and not fits(n):
                lo, hi = 0, n
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if fits(mid):
                        lo = mid
                    else:
                        hi = mid
                n = lo
            if n:
                o = order(n)
                if not b.reserve(o):
                    raise RuntimeError("inconsistent reservation")
                orders.append(o)
            if not n or n < floor(want / lot):
                reason = (
                    "zero_size"
                    if not want
                    else "lot"
                    if want < lot
                    else "participation"
                    if v == n
                    else "capacity"
                )
                self.deny(e, reason, want - n * lot, partial=bool(n))
            self.requests.append(
                dict(
                    event_id=e.event_id,
                    instrument=s,
                    ts_ns=e.ts,
                    session_date=e.session_date,
                    fold_id=e.fold_id,
                    side=side,
                    regime_id=e.regime_id,
                    requested=want,
                    allocated=n * lot,
                    lots=n,
                    **info,
                )
            )
        return orders

    def replay(self, events, sizer=None):
        """Immediate observed-price PAPER proxy, not a prediction of executable fills."""
        exits = self.begin(events)
        for o in self.cancel_requested:
            self.book.cancel(o)
            self.cancellations.append(o.order_id)
        for o in exits:
            self.book.confirm(o, o.reference)
        for o in self.entries(sizer):
            self.book.confirm(o, o.reference)
