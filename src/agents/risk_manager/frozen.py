"""Adapt an in-memory frozen policy and completed history for a PAPER executor."""

from .allocator import Allocator
from .contracts import Limits, Instrument
from .optimal_f import History
from .study import STYLES


class FrozenPaper:
    def __init__(self, manifest, completed=()):
        cfg = manifest["settings"]
        self.last_ts = manifest["asof_ns"]
        self.style, self.fraction = STYLES[manifest["style"]]
        self.history = History(cfg["sizing"])
        self.cost = manifest["cost_bps"]
        self.ids = set()
        self.allocator = Allocator(
            manifest["capital"],
            {s: Instrument(**v) for s, v in cfg["instruments"].items()},
            Limits(
                **(
                    cfg["limits"]
                    | dict(gross_cap=manifest["gross_cap"], roundtrip_bps=self.cost)
                )
            ),
            manifest["allocation"],
        )
        for x in completed:
            if x["cost_bps"] == self.cost:
                if x["exit_ts_ns"] > self.last_ts:
                    raise ValueError("future history")
                self._learn(x)
        if self.style in {"R2", "R3"} and len(self.ids) != manifest["history_count"]:
            raise ValueError("match frozen fixed-unit history before starting PAPER")

    def _learn(self, x):
        if x["entry_id"] in self.ids:
            raise ValueError("duplicate history")
        self.history.add(x["regime_id"], int(x["side"]), float(x["r"]))
        self.ids.add(x["entry_id"])

    def size(self, e, side, max_weight):
        return self.history.size(e, side, self.style, self.fraction, max_weight)

    def begin(self, events, completed=()):
        ts = events[0].ts
        if ts <= self.last_ts:
            raise ValueError("expected next complete PAPER batch")
        for x in completed:
            if x["cost_bps"] != self.cost or not self.last_ts <= x["exit_ts_ns"] < ts:
                raise ValueError("invalid past episode")
            self._learn(x)
        exits = self.allocator.begin(events)
        self.last_ts = ts
        return exits

    def entries(self):
        return self.allocator.entries(self.size)
