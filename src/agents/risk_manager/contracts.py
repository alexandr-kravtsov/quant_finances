"""Mark 1 paper contracts. Prices per share, time UTC ns, quantities signed lots."""

from dataclasses import dataclass
from math import isfinite

HARD_MAX = 3.5
OPEN = {"OPEN_LONG": 1, "OPEN_SHORT": -1}
ACTIONS = set(OPEN) | {"HOLD", "CLOSE", "FLAT", "REVERSE", "REDUCE", "INCREASE"}


@dataclass(frozen=True)
class Instrument:
    lot: int
    sector: str
    short: bool = False
    rank: int = 0

    def __post_init__(self):
        if (
            type(self.lot) != int
            or self.lot <= 0
            or type(self.short) != bool
            or not self.sector
        ):
            raise ValueError("invalid instrument")


@dataclass(frozen=True)
class Limits:
    gross_cap: float = 1.0
    instrument_share: float = 0.4
    sector_share: float = 0.6
    headroom: float = 0.025
    reserve_bps: float = 2
    short_collateral: float = 1.05
    daily_loss: float = 0.04
    max_drawdown: float = 0.12
    long_apr: float = 0.25
    short_apr: float = 0.15
    participation: float = 1.0
    entry_wait_s: float = 5.0
    roundtrip_bps: float = 6.0

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in vars(self).values()):
            raise ValueError("invalid limits")
        if not 0 < self.gross_cap <= HARD_MAX:
            raise ValueError("gross_cap must be in (0,3.5]")
        if (
            not all(
                0 < x <= 1
                for x in (
                    self.instrument_share,
                    self.sector_share,
                    self.daily_loss,
                    self.max_drawdown,
                    self.participation,
                )
            )
            or self.headroom >= 1
            or self.short_collateral < 1
        ):
            raise ValueError("invalid margin or risk limits")

    @property
    def fee(self):
        return self.roundtrip_bps / 20000


@dataclass(frozen=True)
class Event:
    event_id: str
    instrument: str
    decision_ts_ns: int
    available_ts_ns: int
    session_date: str
    price_observed: float | None
    action: str
    desired_side: int = 0
    allow_new_risk: bool = False
    regime_id: str = "UNKNOWN"
    sigma_clock_bps: float | None = None
    H_seconds: float | None = None
    volume_lots: int | None = None
    reduce_lots: int | None = None
    risk_forced: bool = False
    fold_id: str = "demo"
    price_source: str = "LAST_TRADE_PROXY"

    def __post_init__(self):
        if (
            not self.event_id
            or self.action not in ACTIONS
            or self.desired_side not in (-1, 0, 1)
            or type(self.allow_new_risk) != bool
            or type(self.risk_forced) != bool
        ):
            raise ValueError("bad event")
        if self.action == "REVERSE" and not self.desired_side:
            raise ValueError("reverse needs desired_side")
        if self.action in OPEN and self.desired_side not in (0, OPEN[self.action]):
            raise ValueError("side mismatch")
        if self.price_observed is not None and not (
            isfinite(self.price_observed) and self.price_observed > 0
        ):
            raise ValueError("bad price")
        for x in (self.volume_lots, self.reduce_lots):
            if x is not None and (type(x) != int or x < 0):
                raise ValueError("invalid lots")
        if self.action == "REDUCE" and not self.reduce_lots:
            raise ValueError("missing reduce_lots")
        if any(
            type(t) != int or t < 0 for t in (self.decision_ts_ns, self.available_ts_ns)
        ):
            raise ValueError("bad clock")

    @property
    def ts(self):
        return max(self.available_ts_ns, self.decision_ts_ns)


@dataclass(frozen=True)
class Order:
    event: Event
    target_lots: int
    reason: str
    entry: bool
    reference: float

    @property
    def order_id(self):
        return self.event.event_id + ("/open" if self.entry else "/exit")
