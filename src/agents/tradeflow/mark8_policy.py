"""One instance per instrument/session/version. No clock, broker, IO or price lookup."""

from collections import deque
from dataclasses import dataclass
from math import exp, isfinite

NS = 10**9


@dataclass(frozen=True)
class Event:
    event_id: str
    decision_ts_ns: int
    available_ts_ns: int
    p_down: float
    p_flat: float
    p_up: float
    mu_bps: float
    signal_scale: float
    ready: bool = True
    seq: int = 0


@dataclass(frozen=True)
class Intent:
    event_id: str
    q_before: float
    action: str
    desired_side: int
    score: float
    reason: str
    base_target_weight: float | None = None
    risk_forced: bool = False
    urgency: str = "normal"
    denied: bool = False


def sign(x):
    return int(x > 0) - int(x < 0)


class Policy:
    def __init__(
        self,
        mode="state",
        entry=1.0,
        close=1.0,
        reverse=1.25,
        weak="hold",
        confirm=1,
        timeout=15,
        ttl=5,
        agreement=False,
        margin=None,
        params=None,
        h=595,
        cooldown=0,
    ):
        if not (
            entry > 0
            and 0 < close <= reverse
            and confirm >= 1
            and h > 0
            and weak in ("hold", "close", "reduce")
        ):
            raise ValueError("Invalid thresholds")
        if mode not in (
            "state",
            "close_only",
            "reverse",
            "timed",
            "utility",
            "flat",
            "active",
            "latest",
            "morning_short",
        ):
            raise ValueError(mode)
        self.mode, self.entry, self.close, self.reverse = mode, entry, close, reverse
        self.weak, self.confirm, self.timeout, self.ttl = weak, confirm, timeout * NS, ttl * NS
        self.params = params or {}
        self.agreement, self.margin, self.h, self.cooldown = agreement, margin, h, cooldown * NS
        self.reset()

    def reset(self):
        self.prev = (-1, -1)
        self.last_id = None
        self.count = 0
        self.key = None
        self.reduced = False
        self.entered = None
        self.pause = 0
        self.history = deque()
        self.attempted = False
        self.intended = 0.0

    def filled(self, before, after, ts, weight, net_closed=None):
        # Only actual fills can change exposure-dependent state.
        if before * after < 0 or (net_closed is not None and net_closed < 0):
            self.pause = ts + self.cooldown
        if before * after <= 0:
            self.reduced = False
            self.entered = ts if after else None
        elif abs(after) < abs(before):
            self.reduced = True
        self.intended = weight if after else 0.0
        self.count = 0
        self.key = None

    def decide(
        self,
        e,
        q,
        weight,
        *,
        now=None,
        gate=True,
        side_gate=None,
        capacity=True,
        forced=False,
        cutoff=False,
        cost=6.0,
        reason="gate",
    ):
        t = e.decision_ts_ns
        now = t if now is None else now
        side = sign(q)
        s = 0.0

        def intent(action, why, target=None, denied=False, urgent=False):
            return Intent(
                e.event_id,
                q,
                action,
                side if target is None else sign(target),
                s,
                why,
                target,
                urgent,
                "immediate" if urgent else "normal",
                denied,
            )

        def stay(why, denied=False):
            return intent("HOLD" if q else "FLAT", why, denied=denied)

        if cutoff or forced:
            self.prev = max(self.prev, (t, e.seq))
            self.last_id = e.event_id
            self.key = None
            self.count = 0
            return intent("CLOSE" if q else "FLAT", "cutoff" if cutoff else "forced", 0.0, urgent=True)
        if (t, e.seq) <= self.prev or e.event_id == self.last_id:
            return stay("duplicate")
        if t - self.prev[0] > self.timeout:
            self.key = None
        self.prev = (t, e.seq)
        self.last_id = e.event_id
        ps = (e.p_up, e.p_down, e.p_flat)
        if (
            not e.ready
            or not e.available_ts_ns <= t <= now <= t + self.ttl
            or not all(isfinite(x) for x in (*ps, e.mu_bps, e.signal_scale))
            or min(ps) < 0
            or abs(sum(ps) - 1) > 1e-6
            or e.signal_scale <= 0
        ):
            self.key = None
            self.count = 0
            return stay("invalid")
        raw = e.p_up - e.p_down
        s = raw / e.signal_scale
        d = sign(s)
        a = abs(s)
        p = self.params
        m = self.mode
        target = None
        if m == "flat":
            target = 0.0
        elif m == "morning_short":
            if not self.attempted and not q and gate:
                self.attempted = True
                target = -1.0
        elif m == "utility":
            step = p["step"]
            risk = p["risk"]
            best = weight * e.mu_bps - risk * weight**2
            for j in range(round(2 / step) + 1):
                u = -1 + j * step
                if abs(u - weight) < p["band"]:
                    continue
                value = u * e.mu_bps - (cost / 2 + p["edge"]) * abs(u - weight) - risk * u * u
                if value > best + 1e-12:
                    best = value
                    target = u
        elif m in ("latest", "active"):
            if m == "active":
                self.history.append((t, s))
                while t - self.history[0][0] >= self.h * NS:
                    self.history.popleft()
                tau = max(1.0, self.h * p.get("decay", 1.0)) * NS
                weights = [exp((u - t) / tau) for u, v in self.history]
                s = sum(a1 * v for a1, (_, v) in zip(weights, self.history)) / sum(weights)
            desired = max(-1.0, min(1.0, s)) if abs(s) >= self.entry else 0.0
            u = round(desired / p["step"]) * p["step"]
            if abs(u - self.intended) >= p["band"]:
                target = u
        elif not side:
            if a >= self.entry:
                target = float(d)
        elif m == "timed":
            if self.entered is not None and t - self.entered >= self.h * NS:
                target = 0.0
        elif d == -side:
            if m in ("close_only", "reverse"):
                if a >= self.entry:
                    target = float(d) if m == "reverse" else 0.0
            elif a >= self.reverse:
                target = float(d)
            elif a >= self.close or self.weak == "close":
                target = 0.0
            elif self.weak == "reduce" and not self.reduced:
                target = weight / 2
        if target is None or (
            m in ("active", "latest", "utility") and abs(target - self.intended) < 1e-10
        ):
            self.key = None
            return stay("unchanged")
        if not target:
            action = "CLOSE" if q else "FLAT"
        elif not side:
            action = "OPEN_LONG" if target > 0 else "OPEN_SHORT"
        elif side * target < 0:
            action = "REVERSE"
        elif abs(target - weight) < 1e-10:
            return stay("unchanged")
        else:
            action = "REDUCE" if abs(target) < abs(weight) else "INCREASE"
        key = (action, d)
        self.count = self.count + 1 if self.key == key else 1
        self.key = key
        if self.count < self.confirm:
            return stay("confirm")
        if action in ("OPEN_LONG", "OPEN_SHORT", "REVERSE", "INCREASE"):
            if gate and side_gate is not None:
                gate, reason = side_gate[sign(target)]
            veto = (
                reason
                if not gate
                else "capacity"
                if not capacity
                else "cooldown"
                if t < self.pause
                else "agreement"
                if self.agreement and (sign(raw) != sign(target) or sign(e.mu_bps) != sign(target))
                else "edge"
                if self.margin is not None and sign(target) * e.mu_bps <= cost + self.margin
                else None
            )
            if veto:
                if action == "REVERSE":
                    return intent("CLOSE", veto, 0.0, True)
                return stay(veto, True)
        return intent(action, "signal", target)


def variants(theta, h, rules=None):
    r = rules or {}
    early,late,slow = r.get("early",.75), r.get("late",1.25), r.get("slow",1.50)
    if not (0<early<=1<=late<=slow and r.get("pause",60)>=0
            and r.get("confirm_timeout",15)>0 and r.get("ttl",5)>0):
        raise ValueError("Проверьте пороги закрытия, переворота и длительности в 03")
    base = {"entry": theta, "close": theta, "reverse": late * theta, "h": h}
    if r:
        base.update(timeout=r.get("confirm_timeout",15), ttl=r.get("ttl",5))
    settings = {
        "state": {},
        "early_close": {"close": early * theta},
        "late_close": {"close": late * theta, "reverse": slow * theta},
        "reverse": {"reverse": theta},
        "slow_reverse": {"reverse": slow * theta},
        "weak_close": {"weak": "close"},
        "reduce_once": {"weak": "reduce"},
        "confirm2": {"confirm": 2},
        "confirm3": {"confirm": 3},
        "agree": {"agreement": True},
        "edge": {"agreement": True, "margin": r.get("margin",0.0)},
        "pause": {"cooldown": r.get("pause",60)},
    }
    return {k: base | v for k, v in settings.items()}
