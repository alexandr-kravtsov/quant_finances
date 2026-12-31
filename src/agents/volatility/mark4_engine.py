"""Deterministic local clock, signed-lot executor and ledger. No broker dependency."""

import heapq
import math
import pickle
from collections import defaultdict
from src.agents.tradeflow.mark8_policy import Event, Policy, NS
from src.tradeflow.session_clock import cutoff_ns

MS = 10**6


def reduce_only(q, target):
    if target * q <= 0:
        return 0
    return math.copysign(min(abs(q), abs(target)), q)


class Engine:
    """Use start, push, tick, finish. Timestamps are UTC ns. No real-time sleep."""

    def __init__(self, lots, settings):
        self.c = settings
        self.lots = lots
        self.cash = self.control = settings["capital"]
        self.q = {s: 0 for s in lots}
        self.mark = {}
        self.active = {}
        self.pending = {}
        self.orders = []
        self.fills = []
        self.decisions = []
        self.episodes = []
        self.daily = []
        self.queue = []
        self.serial = 0
        self.now = 0
        self.known = True
        self.stats = defaultdict(int)
        self.latency = defaultdict(list)
        self.charges = 0.0
        self.last = {}
        self.day = None

    def snapshot(self):
        return dict(
            cash=self.cash,
            positions=self.q.copy(),
            working={o["order_id"]: o["remaining"] for o in self.pending.values()},
            fills=[x["fill_id"] for x in self.fills],
        )

    @classmethod
    def restore(cls, local_bytes, external):
        # Only use a trusted checkpoint produced by this process.
        e = pickle.loads(local_bytes)
        e.known = e.snapshot() == external
        if not e.known:
            e.stats["unknown"] += 1
            for s, o in list(e.pending.items()):
                if not o["reduce"]:
                    e.cancel(s, None)
        return e

    def nav(self):
        return self.cash + sum(self.q[s] * p * self.lots[s] for s, p in self.mark.items())

    def observe(self):
        nav = self.nav()
        if abs(nav - self.control) > 0.0001 or nav <= 0:
            raise ArithmeticError(dict(time=self.now, nav=nav, control=self.control))
        self.peak = max(self.peak, nav)
        self.dd = min(self.dd, nav / self.peak - 1)

    def schedule(self, at, kind, s, payload=None):
        if at < self.now:
            raise ValueError("timer in the past")
        self.serial += 1
        priority = {"cancel": 0, "close": 1, "stop": 2, "expiry": 3, "signal": 4}[kind]
        heapq.heappush(self.queue, (int(at), priority, self.serial, kind, s, payload))

    def start(self, day, policies):
        if self.day and day <= self.day:
            raise ValueError("session order")
        if self.day and self.now < self.midnight + 86400 * NS - 1:
            self.finish()
        self.day = day
        self.begin = self.peak = self.nav()
        self.dd = 0.0
        self.closed = set()
        self.block = set()
        self.group = {}
        self.seen = {}
        self.processed = set()
        self.kw = policies
        self.rules = {
            s: Policy(**{k: v for k, v in kw.items() if k not in ("stop_bps", "take_bps")})
            for s, kw in policies.items()
        }
        self.stop = cutoff_ns(day, self.c["stop"])
        self.close = cutoff_ns(day, self.c["close"])
        self.midnight = cutoff_ns(day, "00:00")
        if not self.stop < self.close:
            raise ValueError("entry cutoff must precede liquidation")
        for s in policies:
            self.schedule(self.stop, "stop", s)
            self.schedule(self.close, "close", s)
            if self.q[s] or s in self.pending:
                self.block.add(s)
                self.schedule(self.midnight, "close", s)

    def tick(self, t):
        if t < self.now:
            raise ValueError("delivery clock rewind")
        while self.queue and self.queue[0][0] <= t:
            self.now, _, number, kind, s, r = heapq.heappop(self.queue)
            o = self.pending.get(s)
            if kind == "signal":
                if r["session_date"] == self.day:
                    self.signal(s, r)
                else:
                    self.stats["stale_session"] += 1
            elif kind == "stop":
                self.block.add(s)
                if o and not o["reduce"]:
                    self.cancel(s, None)
            elif kind == "close":
                if r is not None and (s not in self.active or self.active[s]["entry_ns"] != r):
                    continue
                if r is None:
                    self.closed.add(s)
                self.target(
                    s,
                    dict(event_id=f"{s}:clock:{self.now}:{number}", decision_ts_ns=self.now),
                    0,
                    False,
                    "CLOSE",
                    "timer",
                )
            elif o and o["order_id"] == r:
                if kind == "expiry" and o["status"] == "cancel_requested":
                    continue
                del self.pending[s]
                o.update(status="cancelled" if kind == "cancel" else "expired", end_ns=self.now)
                if kind == "cancel" and o.get("_retry"):
                    self.target(s, *o["_retry"])
        self.now = t

    def cancel(self, s, retry):
        o = self.pending[s]
        o["_retry"] = retry
        if o["status"] != "cancel_requested":
            o["status"] = "cancel_requested"
            self.schedule(self.now + self.c["cancel_ms"] * MS, "cancel", s, o["order_id"])

    def signal(self, s, r):
        key = (s, r["event_id"])
        if key in self.processed:
            self.stats["repeated_signal"] += 1
            return
        self.processed.add(key)
        c = self.c
        q = self.q[s]
        p = self.mark[s]
        w = q * p * self.lots[s] / self.nav()
        d = r["decision_ts_ns"]
        ok = bool(r.get("vol_ok", False) and r["gate_ns"] <= self.now <= d + c["vol_ttl_ms"] * MS)
        gated = c["variant"] in ("vol", "vol_state")
        fresh = self.now < d + c["ttl_ms"] * MS
        allowed = fresh and s not in self.block and (not gated or ok)
        if c["variant"] in ("wait_full", "ready_state"):
            allowed = allowed and bool(r["ready"])
        sides = (
            {
                n: (r.get("allow_" + k, False), r.get("why_" + k, "missing"))
                for n, k in [(1, "long"), (-1, "short")]
            }
            if gated
            else None
        )
        forced = False
        if q:
            move = math.copysign(1, q) * 1e4 * (p / self.active[s]["entry_price"] - 1)
            kw = self.kw[s]
            forced = bool(
                kw.get("stop_bps")
                and move <= -kw["stop_bps"]
                or kw.get("take_bps")
                and move >= kw["take_bps"]
            )
        e = Event(
            r["event_id"],
            d,
            d,
            r["p_down"],
            r["p_flat"],
            r["p_up"],
            r["mu_bps"],
            r["signal_scale"],
            True,
            r["seq"],
        )
        # Expiry applies to increases only. The policy may still request a reduction.
        reason = (
            "expired"
            if not fresh
            else "entry_cutoff" if s in self.block else "unavailable" if gated else "warmup"
        )
        a = self.rules[s].decide(
            e,
            q,
            w,
            gate=allowed,
            side_gate=sides,
            forced=forced,
            cutoff=s in self.closed,
            cost=c["cost"],
            reason=reason,
        )
        self.target(s, r, a.base_target_weight, allowed and not a.denied, a.action, a.reason)
        row = self.decisions[-1]
        row.update(
            is_signal=True,
            vol_ok=ok,
            denied=a.denied or row["denied"],
            score=a.score,
            desired_side=a.desired_side,
            gate_ns=r["gate_ns"],
            ready=bool(r["ready"]),
            allow_long=r.get("allow_long", False),
            allow_short=r.get("allow_short", False),
        )

    def target(self, s, r, w, allow=True, action="TARGET", reason="signal"):
        c = self.c
        p = self.mark.get(s)
        e = self.nav()
        q = self.q[s]
        o = self.pending.get(s)
        unit = (p or 1) * self.lots[s]
        other = sum(
            max(abs(self.q[k]), abs(self.q[k] + self.pending.get(k, {}).get("remaining", 0)))
            * self.mark[k]
            * self.lots[k]
            for k in self.mark
            if k != s
        )
        cap = max(0, e * c["gross"] - other)
        row = dict(
            instrument=s,
            day=self.day,
            event_id=r["event_id"],
            decision_ts_ns=r["decision_ts_ns"],
            available_ns=self.now,
            q_before=q,
            action=action,
            reason=reason,
            desired=w,
            equity=e,
            cash=self.cash,
            working=o["remaining"] if o else 0,
            reserved=other,
            limit=cap,
            mark=p,
            fees=self.charges,
            denied=False,
            base="portfolio",
            forced=reason in ("timer", "forced", "cutoff"),
            next_timer=self.queue[0][0] if self.queue else None,
        )
        self.decisions.append(row)
        if w is None or not p:
            row["result"] = "hold" if p else "no_price"
            return
        if not math.isfinite(w) or e <= 0:
            raise ValueError("invalid risk state")
        expiry = r["decision_ts_ns"] + c["ttl_ms"] * MS
        if c["variant"] in ("vol", "vol_state"):
            expiry = min(expiry, r["decision_ts_ns"] + c["vol_ttl_ms"] * MS)
        limit_reason = (
            "unknown_state"
            if not self.known
            else (
                "session"
                if s in self.block or s in self.closed
                else (
                    "expired"
                    if self.now >= expiry
                    else "short_disabled" if w < 0 and not c["short"] else "gate" if not allow else ""
                )
            )
        )
        value = min(abs(w) * e, cap) * c["budget"]
        raw = math.copysign(value / unit, w)
        if c["integer"]:
            raw = math.copysign(math.floor(abs(raw)), w)
        target = reduce_only(q, raw) if limit_reason or action == "REDUCE" else raw
        if action == "INCREASE" and abs(target) < abs(q):
            target = q
        row.update(
            target=target,
            after_weight=target * unit / e,
            denied=bool(limit_reason and raw != target or abs(w) * e > cap + 1e-8),
            risk_reason=limit_reason or ("gross_limit" if abs(w) * e > cap else "pass"),
            unknown=not self.known,
            legacy_skip=bool(target * q > 0 and target != q),
        )
        retry = (r, w, allow, action, reason)
        if o:
            row["order_id"] = o["order_id"]
            if o["reduce"] and o["remaining"] == -q and target != 0 and o.get("_reverse") is None:
                row.update(result="mandatory_exit_pending", denied=True)
            elif q + o["remaining"] == target and o["status"] != "cancel_requested":
                if target == 0:
                    o["_reverse"] = None
                row.update(result="already_working")
            else:
                self.cancel(s, retry)
                row["result"] = "await_cancel"
            return
        reverse = q * target < 0
        delta = (0 if reverse else target) - q
        if abs(delta) < 1e-10:
            row["result"] = (
                "unchanged"
                if not w or abs(w * e / unit - q) < 1e-9
                else "blocked" if row["denied"] else "lot_rounding"
            )
            return
        reduce = delta * q < 0 and abs(delta) <= abs(q)
        sent = (
            self.now
            + int(r.get("send_ms", c["send_ms"]) if c.get("use_measurements", True) else c["send_ms"])
            * MS
        )
        end = min(expiry, sent + c["wait_ms"] * MS, self.stop) if not reduce else 2**63 - 1
        if sent >= end:
            row["result"] = "expired_before_send"
            return
        key = f"{c.get('simulation_id','local')}:{s}:{len(self.orders)+1}"
        o = dict(
            instrument=s,
            day=self.day,
            event_id=r["event_id"],
            order_id=key,
            submitted_ns=sent,
            expiry_ns=end,
            delta=delta,
            side="BUY" if delta > 0 else "SELL",
            remaining=delta,
            confirmed=0.0,
            status="working",
            reduce=reduce,
            weight=w,
            _reverse=retry if reverse else None,
        )
        self.orders.append(o)
        self.latency["send"].append((sent - self.now) / MS)
        row.update(result="submitted", order_id=key)
        if c["reject_every"] and len(self.orders) % c["reject_every"] == 0:
            o.update(status="rejected", end_ns=sent)
            row["result"] = "rejected"
        else:
            self.pending[s] = o
            if not reduce:
                self.schedule(end, "expiry", s, key)

    def fill(self, s, t, p, size):
        o = self.pending.get(s)
        if not o or t <= o["submitted_ns"] or (not self.known and not o["reduce"]):
            return
        c = self.c
        left = o["remaining"]
        volume = min(abs(left), size * c["participation"]) if c["participation"] else abs(left)
        if c["integer"]:
            volume = math.floor(volume)
        if not volume:
            return
        delta = math.copysign(volume, left)
        price = p * (1 + math.copysign((c["spread"] / 2 + c["slip"]) / 1e4, delta))
        # For H1 re-check the common gross bound at the executable price.
        if not o["reduce"] and c.get("risk_mode") == "H1":
            reserved = sum(
                max(abs(self.q[k]), abs(self.q[k] + self.pending.get(k, {}).get("remaining", 0)))
                * self.mark[k]
                * self.lots[k]
                for k in self.mark
                if k != s
            )
            room = self.nav() * c["gross"] - reserved - abs(self.q[s]) * p * self.lots[s]
            per_lot = self.lots[s] * (p + c["gross"] * (abs(price - p) + price * c["cost"] / 20000))
            allowed = max(0, room / per_lot)
            volume = min(volume, math.floor(allowed) if c["integer"] else allowed)
            if volume < 1e-10:
                del self.pending[s]
                o.update(status="capacity_cancelled", end_ns=self.now)
                if o.get("_retry"):
                    self.target(s, *o["_retry"])
                return
            delta = math.copysign(volume, left)
        notional = delta * price * self.lots[s]
        fee = abs(notional) * c["cost"] / 20000
        self.charges += fee
        self.control += delta * (p - price) * self.lots[s] - fee
        self.cash -= notional + fee
        before = self.q[s]
        self.q[s] += delta
        o["remaining"] -= delta
        o["confirmed"] += delta
        if not before:
            self.active[s] = dict(
                instrument=s,
                day=self.day,
                event_id=o["event_id"],
                entry_ns=self.now,
                entry_price=price,
                net=0.0,
                side="long" if delta > 0 else "short",
            )
            if self.kw[s].get("mode") == "timed":
                self.schedule(self.now + self.kw[s]["h"] * NS, "close", s, self.now)
        a = self.active[s]
        a["net"] -= notional + fee
        if not self.q[s]:
            self.episodes.append(self.active.pop(s) | dict(exit_ns=self.now, closed=True))
        self.rules[s].filled(
            before,
            self.q[s],
            self.now,
            self.q[s] * self.lots[s] * p / self.nav() if o["remaining"] else o["weight"],
            a["net"] if not self.q[s] else None,
        )
        o["last_price"] = price
        o["commission"] = o.get("commission", 0.0) + fee
        self.latency["execution"].append((self.now - o["submitted_ns"]) / MS)
        self.fills.append(
            dict(
                instrument=s,
                day=self.day,
                event_id=o["event_id"],
                order_id=o["order_id"],
                fill_id=len(self.fills) + 1,
                filled_ts_ns=t,
                submitted_ts_ns=o["submitted_ns"],
                available_ns=self.now,
                side=o["side"],
                delta_lots=delta,
                lot_size=self.lots[s],
                price=price,
                mark=p,
                fee=fee,
                q_before=before,
                q_after=self.q[s],
                cash=self.cash,
                equity=self.nav(),
                remaining=o["remaining"],
                friction=abs(price - p) * volume * self.lots[s],
            )
        )
        if not o["remaining"]:
            del self.pending[s]
            o.update(status="filled", end_ns=self.now)
            retry = o.get("_retry", o["_reverse"])
            if retry:
                self.target(s, *retry)
        elif o["status"] != "cancel_requested":
            o["status"] = "partial"

    def push(self, s, t, received, key, p, size, side, signals=(), complete=False):
        if (
            s not in self.rules
            or key is None
            or not str(key)
            or isinstance(key, float)
            and not math.isfinite(key)
            or not 0 < p < float("inf")
            or not 0 < size < float("inf")
            or side not in (-1, 1)
            or not self.midnight <= t <= received < self.midnight + 86400 * NS
        ):
            raise ValueError(dict(reason="invalid trade", symbol=s, tradeno=key, ts=t))
        k = (s, key)
        if k in self.seen:
            if self.seen[k] != (t, p, size, side):
                self.stats["conflict"] += 1
                self.block.add(s)
                raise ValueError(
                    dict(reason="conflict", key=k, prior=self.seen[k], current=[t, p, size, side])
                )
            self.stats["duplicate"] += 1
            return "duplicate"
        self.tick(received)
        self.seen[k] = (t, p, size, side)
        if t < self.last.get(s, 0) or (t == self.last.get(s, 0) and s not in self.group):
            self.stats["late"] += 1
            return "late"
        self.stats["accepted"] += 1
        self.control += self.q[s] * self.lots[s] * (p - self.mark.get(s, p))
        self.mark[s] = p
        self.fill(s, t, p, size)
        self.observe()
        if t > self.last.get(s, 0):
            self.release(s)
        self.last[s] = t
        if signals and self.group.get(s):
            if self.group[s] != signals:
                raise ValueError("inconsistent timestamp snapshots")
        elif signals or s not in self.group:
            self.group[s] = signals
        if complete:
            self.release(s)
        return "accepted"

    def release(self, s):
        for r in self.group.pop(s, ()):
            if (
                r["instrument"] != s
                or r["decision_ts_ns"] != self.last[s]
                or r["session_date"] != self.day
                or r["H_seconds"] != self.kw[s]["h"]
                or r["model_sha256"] != self.c["versions"][s]
            ):
                raise ValueError(dict(reason="snapshot mismatch", instrument=s, row=r))
            ready = max(self.now, r["available_ts_ns"])
            timing = r if self.c.get("use_measurements", True) else {}
            calc = ready + int(timing.get("calc_ms", self.c["calc_ms"])) * MS
            gate = ready + int(timing.get("gate_ms", self.c["gate_ms"])) * MS
            at = (
                max(calc, min(gate, calc + self.c["gate_wait_ms"] * MS))
                if self.c["variant"] in ("vol_state", "vol")
                else calc
            )
            for k, v in dict(
                group=self.now - r["decision_ts_ns"],
                compute=calc - ready,
                gate=gate - ready,
                total=at - r["decision_ts_ns"],
            ).items():
                self.latency[k].append(v / MS)
            self.schedule(at, "signal", s, r | dict(gate_ns=gate))

    def finish(self):
        self.tick(self.midnight + 86400 * NS - 1)
        incomplete = sum(map(len, self.group.values())) + sum(
            kind == "signal" for _, _, _, kind, s, r in self.queue
        )
        self.daily.append(
            dict(
                day=self.day,
                equity=self.nav(),
                net=self.nav() - self.begin,
                daily_return=self.nav() / self.begin - 1,
                drawdown=self.dd,
                residual=sum(abs(self.q[s]) * p * self.lots[s] for s, p in self.mark.items()),
                working=len(self.pending),
                incomplete=incomplete,
                cash=self.cash,
                fees_total=self.charges,
                unknown=not self.known,
            )
        )
