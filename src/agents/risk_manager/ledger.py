"""One chronological paper account. Never reuse short-sale proceeds as buying power."""

from math import isfinite
from .contracts import Order

YEAR = 365 * 86400 * 10**9


class Ledger:
    def __init__(self, capital, instruments, limits):
        if not instruments or not isfinite(capital) or capital <= 0:
            raise ValueError("capital/universe")
        self.spec = dict(instruments)
        self.limits = limits
        self.initial = self.cash = self.peak = self.start = float(capital)
        self.qty = dict.fromkeys(instruments, 0)
        self.prices = {}
        self.observed = {}
        self.pending = {}
        self.used = set()
        self.fills = []
        self.episodes = []
        self.active = {}
        self.fees = self.funding = self.turnover = 0.0
        self.day = self.now = None
        self.kill = None
        self.liquidate = set()
        self.unavailable = set()
        self.ruin = False
        self.min_dd = 0.0

    def value(self, s):
        return self.qty[s] * self.spec[s].lot * self.prices.get(s, 0.0)

    @property
    def equity(self):
        return self.cash + sum(self.value(s) for s in self.spec)

    @property
    def gross(self):
        return sum(abs(self.value(s)) for s in self.spec)

    def snapshot(self):
        v = {s: self.value(s) for s in self.spec}
        eq = self.cash + sum(v.values())
        reserved, extra = self.exposure()
        return dict(
            cash=self.cash,
            equity=eq,
            gross=sum(map(abs, v.values())),
            net=sum(v.values()),
            positions=sum(x != 0 for x in self.qty.values()),
            lots=self.qty.copy(),
            pending={s: o.target_lots for s, o in self.pending.items()},
            reserved_gross=sum(reserved.values()) - sum(map(abs, v.values())),
            reserved_cost=extra,
            fees=self.fees,
            funding=self.funding,
            turnover=self.turnover,
            kill=self.kill,
            unresolved=sorted(self.liquidate),
            ruin=self.ruin,
        )

    def advance(self, ts, day, marks):
        if self.now is not None and (ts < self.now or day < self.day):
            raise ValueError("out of order")
        if any(
            s not in self.spec or (p is not None and (not isfinite(p) or p <= 0))
            for s, p in marks.items()
        ):
            raise ValueError("bad mark")
        if self.day != day:
            if self.kill == "daily_loss":
                self.kill = None
            self.day = day
            self.start = self.equity
        if self.now is not None and ts > self.now:
            long = sum(max(self.value(s), 0.0) for s in self.spec)
            short = long - (self.equity - self.cash)
            charges = [
                (
                    max(0.0, long - max(0.0, self.equity)) * self.limits.long_apr,
                    long,
                    1,
                ),
                (max(0.0, short) * self.limits.short_apr, short, -1),
            ]
            for annual, total, side in charges:
                amount = annual * (ts - self.now) / YEAR
                if total > 0 and amount:
                    self.cash -= amount
                    self.funding += amount
                    for s, a in self.active.items():
                        if a["side"] == side:
                            a["funding"] += amount * abs(self.value(s)) / total
        self.now = ts
        for s, p in marks.items():
            if p is None:
                self.unavailable.add(s)
            else:
                self.prices[s] = p
                self.observed[s] = ts
                self.unavailable.discard(s)
        self.check()

    def check(self):
        e = self.equity
        self.peak = max(self.peak, e)
        self.min_dd = min(self.min_dd, e / self.peak - 1)
        if e <= 0:
            self.kill = "ruin"
            self.ruin = True
        elif e <= self.peak * (1 - self.limits.max_drawdown):
            self.kill = "drawdown"
        elif e <= self.start * (1 - self.limits.daily_loss) and not self.kill:
            self.kill = "daily_loss"
        if self.kill or not self.feasible(include_pending=False):
            self.liquidate.update(s for s, q in self.qty.items() if q)

    def exposure(self, include_pending=True):
        v = {s: abs(self.value(s)) for s in self.spec}
        cost = 0.0
        if include_pending:
            for s, o in self.pending.items():
                x = (
                    abs(o.target_lots - self.qty[s])
                    * self.spec[s].lot
                    * max(o.reference, self.prices[s])
                )
                cost += x * (self.limits.fee + self.limits.reserve_bps / 1e4)
                if o.entry:
                    v[s] += x
        return v, cost

    def feasible(self, include_pending=True, admission=False):
        v, cost = self.exposure(include_pending)
        c = self.limits
        cap = (
            (self.equity - cost) * c.gross_cap * (1 - c.headroom if admission else 1.0)
        )
        sectors = {}
        collateral = 0.0
        for s, x in v.items():
            spec = self.spec[s]
            target = (
                self.pending[s].target_lots
                if include_pending and s in self.pending and self.pending[s].entry
                else self.qty[s]
            )
            collateral += x * (c.short_collateral if target < 0 else 1.0)
            sectors[spec.sector] = sectors.get(spec.sector, 0.0) + x
            if x > cap * c.instrument_share:
                return False
        return collateral <= cap and max(sectors.values()) <= cap * c.sector_share

    def reserve(self, o: Order):
        s = o.event.instrument
        q = self.qty[s]
        t = o.target_lots
        if self.now != o.event.ts or s in self.pending or o.order_id in self.used:
            raise ValueError("stale or duplicate")
        if type(t) != int or t == q or q * t < 0 or o.entry != (abs(t) > abs(q)):
            raise ValueError("invalid leg")
        if (
            self.observed.get(s) != self.now
            or s in self.unavailable
            or self.prices.get(s) != o.reference
            or o.reference != o.event.price_observed
        ):
            raise ValueError("no fresh price")
        if o.entry and (
            o.event.risk_forced
            or self.now - o.event.decision_ts_ns > self.limits.entry_wait_s * 1e9
            or self.kill
            or self.liquidate
            or not o.event.allow_new_risk
            or (t < 0 and not self.spec[s].short)
        ):
            return False
        self.pending[s] = o
        if o.entry and not self.feasible(admission=True):
            del self.pending[s]
            return False
        self.used.add(o.order_id)
        return True

    def cancel(self, order):
        if self.pending.get(order.event.instrument) != order:
            raise ValueError("unknown reservation")
        del self.pending[order.event.instrument]

    def confirm(self, order, price, lots=None, *, reported=False):
        """Simulate a fill at the current marked price. Partial quantity is unsigned."""
        e = order.event
        s = e.instrument
        if self.pending.get(s) != order:
            raise ValueError("order not pending")
        if (
            self.observed.get(s) != self.now
            or price != self.prices.get(s)
            or s in self.unavailable
        ):
            raise ValueError("mark fill price first")
        # A confirmed paper receipt is a fact even if cancellation was requested.
        # The default Mark 1 simulator still rejects unsafe hypothetical fills.
        if order.entry and not reported and (
            self.kill
            or self.liquidate
            or not self.feasible()
            or self.now - e.decision_ts_ns > self.limits.entry_wait_s * 1e9
        ):
            raise ValueError("cancel unsafe or stale entry")
        q = self.qty[s]
        remaining = order.target_lots - q
        n = abs(remaining) if lots is None else lots
        if type(n) != int or not 0 < n <= abs(remaining):
            raise ValueError("fill quantity")
        d = n if remaining > 0 else -n
        signed = d * price * self.spec[s].lot
        fee = abs(signed) * self.limits.fee
        self.cash -= signed + fee
        self.turnover += abs(signed)
        self.fees += fee
        self.qty[s] += d
        if self.qty[s] == order.target_lots:
            self.cancel(order)
        if not q:
            self.active[s] = dict(
                instrument=s,
                side=1 if d > 0 else -1,
                entry_ts_ns=self.now,
                regime_id=e.regime_id,
                entry_fold=e.fold_id,
                committed=0.0,
                gross_pnl=0.0,
                fees=0.0,
                funding=0.0,
            )
        a = self.active[s]
        a["gross_pnl"] -= signed
        a["fees"] += fee
        if order.entry:
            a["committed"] += abs(signed)
        if not self.qty[s]:
            net = a["gross_pnl"] - a["fees"] - a["funding"]
            self.episodes.append(
                self.active.pop(s)
                | dict(
                    exit_ts_ns=self.now,
                    net_pnl=net,
                    r=net / a["committed"],
                    fold_id=e.fold_id,
                )
            )
            self.liquidate.discard(s)
        self.check()
        self.fills.append(
            dict(
                event_id=e.event_id,
                order_id=order.order_id,
                instrument=s,
                session_date=self.day,
                fold_id=e.fold_id,
                submitted_ts_ns=e.ts,
                filled_ts_ns=self.now,
                price_source=e.price_source,
                side="BUY" if d > 0 else "SELL",
                delta_lots=d,
                price=price,
                fee=fee,
                turnover=abs(signed),
                before=q,
                after=self.qty[s],
                gross=self.gross,
                net=self.equity - self.cash,
                equity=self.equity,
                reason=order.reason,
                entry=order.entry,
            )
        )
