"""Решение о цели без денег, заявок и ввода-вывода. Все доли подписанные."""

from dataclasses import dataclass
from math import floor, ceil, isfinite, isclose
from .contracts import ACTIONS

NS = 10**9
SCHEMA = "jerichon.risk.v2"


def sign(x):
    return int(x > 0) - int(x < 0)


def toward_zero(x):
    # Защита только от ошибки представления целого (например 0.7/0.01).
    n = round(x)
    return int(n) if abs(n - x) < 1e-10 else sign(x) * floor(abs(x))


def delta_lots(target, filled, working):
    return target - filled - working


def optimal_lots(current, unit, low, high, mu, sigma, gamma, cost):
    """Точное одномерное решение на решётке. unit = P * L / E."""
    if (
        not all(isfinite(x) for x in (unit, mu, sigma, gamma, cost))
        or min(unit, gamma) <= 0
        or min(sigma, cost) < 0
        or low > high
    ):
        raise ValueError("invalid objective")
    if any(type(x) is not int for x in (current, low, high)):
        raise TypeError("integer lots required")
    a = gamma * sigma * sigma
    w = current * unit
    g = mu - a * w
    candidates = {low, high, min(high, max(low, current))}
    if a > 0 and abs(g) > cost:
        z = (mu - sign(g) * cost) / a
        z = min(high * unit, max(low * unit, z)) / unit
        candidates.update((max(low, floor(z)), min(high, ceil(z))))

    def utility(k):
        x = k * unit
        return mu * x - a * x * x / 2 - cost * abs(x - w)

    best = max(utility(k) for k in candidates)
    return min(
        (
            k
            for k in candidates
            if isclose(utility(k), best, abs_tol=1e-16, rel_tol=1e-13)
        ),
        key=lambda k: (abs(k - current), abs(k), k),
    )


@dataclass(frozen=True)
class Signal:
    event_id: str
    instrument: str
    decision_ns: int
    available_ns: int
    until_ns: int
    horizon_s: int
    action: str
    u: float | None
    run_id: str = "paper"
    model_id: str = "manual"
    parent_id: str = ""
    seq: int = 0
    fold_id: str = "paper"
    window: int = 0
    p_up: float = 0.5
    p_down: float = 0.5
    p_flat: float = 0.0
    mu_bps: float | None = None
    sigma_bps: float | None = None
    vol_ready: bool = False
    allow_long: bool = False
    allow_short: bool = False
    vol_available_ns: int | None = None
    vol_horizon_s: int | None = None
    vol_until_ns: int | None = None
    vol_model_id: str = ""
    forced: bool = False
    price_fresh: bool = True
    time_left_s: float = 86400.0
    half_spread_bps: float | None = None
    slippage_bps: float = 0.0
    persistence: float = 0.0
    net_mu: bool = False
    desired_side: int = 0
    schema_version: str = SCHEMA

    def __post_init__(self):
        if (
            not self.event_id
            or not self.instrument
            or self.action not in ACTIONS
            or self.schema_version != SCHEMA
        ):
            raise ValueError("signal identity")
        if (
            self.horizon_s <= 0
            or self.desired_side not in (-1, 0, 1)
            or self.until_ns < self.decision_ns
            or min(self.decision_ns, self.available_ns) < 0
        ):
            raise ValueError("clock or side")
        if self.u is not None and (not isfinite(self.u) or abs(self.u) > 1):
            raise ValueError("ticker weight")
        if (
            self.action in ("OPEN_LONG", "OPEN_SHORT")
            and self.u is not None
            and self.u
            and (self.u > 0) != (self.action == "OPEN_LONG")
        ):
            raise ValueError("side conflict")
        if (
            not 0 <= self.persistence <= 1
            or not isfinite(self.slippage_bps)
            or self.slippage_bps < 0
            or (
                self.half_spread_bps is not None
                and not (0 <= self.half_spread_bps < float("inf"))
            )
        ):
            raise ValueError("bad costs")
        p = (self.p_down, self.p_flat, self.p_up)
        if min(p) < 0 or not abs(sum(p) - 1) < 1e-6:
            raise ValueError("probabilities")

    def ready_vol(self, now):
        return (
            self.vol_ready
            and self.vol_horizon_s == self.horizon_s
            and self.vol_available_ns is not None
            and self.vol_available_ns <= now
            and self.vol_until_ns is not None
            and now <= self.vol_until_ns
        )

    def target(self):
        if self.action in ("CLOSE", "FLAT"):
            return 0.0
        if self.action == "HOLD":
            return None
        if self.u is not None:
            return self.u
        if self.action in ("OPEN_LONG", "OPEN_SHORT"):
            return 1.0 if self.action == "OPEN_LONG" else -1.0
        if self.action == "REVERSE" and self.desired_side:
            return float(self.desired_side)
        raise ValueError("нужна явная доля для изменения объёма")


@dataclass(frozen=True)
class Rule:
    kind: str = "H1"
    band: float = 0.0
    coeff: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)
    bmax: float = 0.25
    edge: bool = False
    step: float = 1.0
    dynamic: bool = False
    fast_reduce: bool = False
    via_zero: bool = False
    gamma: float = 100.0
    epsilon: float = 1e-8
    clock_s: float = 3600.0
    strength: float = 0.4
    friction: float = 1.0
    entry_budget: float = 0.998
    scale: float = 1.0
    guard_s: float = 0.0

    def __post_init__(self):
        if self.kind not in ("H1", "H2", "H3", "H4", "sign", "mark8", "H23"):
            raise ValueError("strategy")
        if (
            len(self.coeff) != 5
            or not all(
                isfinite(v)
                for v in (
                    *self.coeff,
                    self.gamma,
                    self.clock_s,
                    self.epsilon,
                    self.bmax,
                    self.band,
                    self.friction,
                    self.strength,
                    self.guard_s,
                )
            )
            or min(self.epsilon, self.gamma, self.clock_s) <= 0
            or min(self.band, self.bmax, self.friction, self.guard_s) < 0
            or not (
                0 < self.step <= 1
                and 0 <= self.scale <= 1
                and 0 < self.entry_budget <= 1
            )
        ):
            raise ValueError("rule parameters")


@dataclass(frozen=True)
class Target:
    raw: int
    desired: int
    width: float = 0.0
    step: float = 1.0
    why: str = "target"
    one_way: float = 0.0


def propose(s, rule, q, unit, budget, fee, now, initial_ratio=1.0, max_weight=None):
    """Чистая математика. unit и budget выражены в долях капитала портфеля."""
    u = s.target()
    cost = fee + ((s.half_spread_bps or 0.0) + s.slippage_bps) * 1e-4
    if u is None:
        return Target(q, q, why="hold", one_way=cost)
    weight = u * budget
    w = q * unit
    raw = toward_zero(weight / unit)
    close = not u or s.action == "CLOSE"
    if close:
        return Target(0, 0, why="mandatory" if s.forced else "zero", one_way=cost)
    if s.action == "REDUCE" or s.forced:
        raw = sign(q) * min(abs(raw), abs(q)) if q * u > 0 else 0
        if s.forced:
            return Target(raw, raw, why="mandatory_reduce", one_way=cost)
    if rule.kind == "sign":
        target = (
            q
            if sign(u) == sign(q)
            else sign(u)
            * toward_zero(
                min(1.0, initial_ratio) * budget * rule.scale / (unit * (1 + fee))
            )
        )
        return Target(raw, target, why="full_capital_proxy", one_way=cost)
    if rule.kind == "mark8":
        target = (
            raw
            if s.action == "REDUCE"
            else toward_zero(weight * rule.entry_budget * rule.scale / unit)
        )
        if s.action == "INCREASE" and abs(target) < abs(q):
            target = q
        return Target(raw, target, why="mark8", one_way=cost)
    sigma = (
        s.sigma_bps * 1e-4
        if s.sigma_bps is not None
        and isfinite(s.sigma_bps)
        and s.sigma_bps >= 0
        and s.ready_vol(now)
        else None
    )
    if rule.kind == "H4":
        if (
            sigma is None
            or s.mu_bps is None
            or not isfinite(s.mu_bps)
            or not s.price_fresh
        ):
            return Target(
                raw,
                0 if q * u < 0 else (raw if abs(raw) < abs(q) else q),
                why="forecast_missing",
                one_way=cost,
            )
        maxlots = toward_zero(budget / unit)
        if s.action == "REDUCE":
            maxlots = min(maxlots, abs(raw))
        lo, hi = (0, maxlots) if u > 0 else (-maxlots, 0)
        # net_mu означает, что весь односторонний тариф уже учтён в прогнозе.
        k = optimal_lots(
            q,
            unit,
            lo,
            hi,
            s.mu_bps * 1e-4,
            sigma,
            rule.gamma,
            0.0 if s.net_mu else cost,
        )
        return Target(raw, k, why="utility", one_way=cost)
    if (
        rule.kind in ("H2", "H3", "H23")
        and max_weight is not None
        and not (rule.kind == "H3" and rule.step == 1 and not rule.dynamic and not rule.via_zero)
        and not (rule.kind == "H2" and (rule.bmax == 0 or (rule.band == 0 and not any(rule.coeff))))
        and abs(weight) > max_weight
        and abs(weight) > abs(w)
    ):
        weight = sign(weight) * max_weight
    width = 0.0
    step = 1.0
    strength = abs(s.p_up - s.p_down)
    friction = cost / max(sigma or 0.0, rule.epsilon)
    if rule.kind in ("H2", "H23"):
        b0, b1, b2, b3, b4 = rule.coeff
        h = max(0.0, min(1.0, 1.0 - s.time_left_s / rule.clock_s))
        width = min(
            rule.bmax,
            max(
                0.0,
                rule.band * budget
                + b0
                + b1 * friction
                + b2 * (1 - strength)
                + b3 * abs(w)
                + b4 * h,
            ),
        )
        if abs(weight - w) <= width + 1e-14 and width > 0:
            return Target(raw, q, width, 1.0, "band", cost)
        if rule.edge:
            weight -= sign(weight - w) * width
    if rule.kind in ("H3", "H23"):
        step = rule.step
        if rule.dynamic:
            step = min(
                1.0,
                max(
                    0.01,
                    (step + rule.strength * strength * s.persistence)
                    / (1 + rule.friction * friction),
                ),
            )
        if rule.via_zero and w * weight < 0:
            weight = 0.0
        if rule.fast_reduce and (w * weight <= 0 and w or abs(weight) < abs(w)):
            step = 1.0
        weight = w + step * (weight - w)
    k = toward_zero(weight / unit)
    if s.action == "REDUCE":
        k = sign(q) * min(abs(q), abs(k)) if k * q > 0 else 0
    return Target(raw, k, width, step, "round" if q == k else "target", cost)
