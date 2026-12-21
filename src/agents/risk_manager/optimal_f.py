"""Expanding, completed fixed-unit history. All returns in decimals."""

from dataclasses import dataclass
from math import isfinite, sqrt
import numpy as np


@dataclass(frozen=True)
class Estimate:
    n: int
    loss: float
    stress: float
    f: float | None
    reason: str

    @property
    def weight(self):
        return None if self.f is None else self.f / self.stress


def log_growth(returns, w):
    a = np.asarray(returns, dtype=float) * w
    if not np.isfinite(a).all() or np.any(a <= -1):
        return -np.inf
    return float(np.log1p(a).sum())


def estimate(returns, min_n=30, scenario_loss=0.05):
    r = np.asarray(returns, dtype=float)
    if (
        r.ndim != 1
        or not np.isfinite(r).all()
        or min_n < 1
        or not isfinite(scenario_loss)
        or scenario_loss < 0
    ):
        raise ValueError("bad sample")
    n = len(r)
    loss = max(0.0, float(-r.min())) if n else 0.0
    stress = max(loss, scenario_loss, 1.5 * float(np.quantile(-r, 0.975)) if n else 0.0)
    if n < min_n or not loss:
        return Estimate(n, loss, stress, None, "sparse" if n < min_n else "no_loss")
    x = r / loss
    if x.sum() <= 0:
        return Estimate(n, loss, stress, 0.0, "nonpositive")
    lo, hi = 0.0, 1.0 - 1e-12
    for _ in range(48):
        mid = (lo + hi) / 2
        if np.sum(x / (1 + mid * x)) > 0:
            lo = mid
        else:
            hi = mid
    return Estimate(n, loss, stress, lo, "fit")


class History:
    def __init__(self, params):
        self.p = params
        self.pool = []
        self.groups = {}
        self.cache = {}

    def add(self, regime, side, r):
        if not isfinite(r):
            raise ValueError("bad episode")
        self.pool.append(r)
        self.groups.setdefault((regime, side), []).append(r)
        self.cache.clear()

    def fit(self, key=None):
        if key not in self.cache:
            self.cache[key] = estimate(
                self.pool if key is None else self.groups.get(key, []),
                self.p["min_n" if key is None else "bucket_n"],
                self.p["scenario_loss"],
            )
        return self.cache[key]

    def size(self, e, side, kind, fraction, max_weight):
        """Absolute equity fraction, clipped to the available strategy budget."""
        p = self.p
        info = dict(
            n=len(self.pool),
            bucket_n=0,
            source=kind,
            shrink_weight=0.0,
            f_star=None,
            stress=None,
        )
        w = max_weight * fraction
        if kind in ("R2", "R3"):
            fit = self.fit()
            info.update(f_star=fit.f, stress=fit.stress, source=fit.reason)
            raw = fit.weight
            if kind == "R3" and e.regime_id != "UNKNOWN" and raw is not None:
                b = self.fit((e.regime_id, side))
                info.update(bucket_n=b.n, bucket_f=b.f)
                if b.weight is not None:
                    k = b.n / (b.n + p["shrink"])
                    raw = k * b.weight + (1 - k) * raw
                    info.update(shrink_weight=k, source="regime_side")
            w = p["fallback"] * max_weight if raw is None else fraction * raw
        elif kind == "R4":
            if all(
                x is not None and isfinite(x) and x > 0
                for x in (e.sigma_clock_bps, e.H_seconds)
            ):
                sigma = e.sigma_clock_bps * sqrt(p["reference_h"] / e.H_seconds)
                w = max_weight * p["target_bps"] / max(p["floor_bps"], sigma)
            else:
                w = p["fallback"] * max_weight
                info.update(source="no_sigma")
        elif kind not in ("R0", "R1"):
            raise ValueError(kind)
        if not isfinite(w) or w < 0:
            raise ValueError("invalid size")
        return min(w, max_weight), info | dict(
            raw_weight=w, multiplier=min(w / max_weight, 1.0) if max_weight else 0.0
        )
