"""Strict v1 tape reader and two reproducible development fixtures."""

import json
from src.tradeflow import session_clock as clock
import hashlib
from pathlib import Path
from itertools import groupby
import numpy as np
import pandas as pd
from .contracts import Event, OPEN


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def synthetic(cfg):
    rng = np.random.default_rng(5301)
    records = []
    dates = pd.bdate_range("2025-01-13", periods=15)
    prices = dict(
        zip(
            cfg["instruments"],
            [120.0, 400.0, 500.0, 60.0, 3800.0] + [100.0] * len(cfg["instruments"]),
        )
    )
    for i, date in enumerate(dates):
        day = str(date.date())
        t = int(date.tz_localize("Europe/Moscow").value) + 10 * 3600 * 10**9
        for k in range(12):
            for j, s in enumerate(prices):
                seq = k % 4
                side = 1 if (j + i + k // 4) % 2 == 0 else -1
                act = [
                    ("OPEN_LONG" if side > 0 else "OPEN_SHORT"),
                    "HOLD",
                    "REVERSE",
                    "CLOSE",
                ][seq]
                if i == 7:
                    act = "HOLD"
                if seq == 2:
                    side = -side
                ts = t + k * 600 * 10**9
                prices[s] *= np.exp(rng.normal(0, 0.004))
                records.append(
                    dict(
                        event_id=f"{s}-{ts}-0",
                        instrument=s,
                        session_date=day,
                        decision_ts_ns=ts,
                        available_ts_ns=ts,
                        price_observed=prices[s],
                        action=act,
                        desired_side=side,
                        allow_new_risk=bool(rng.random() > 0.06),
                        regime_id=("TREND" if i % 2 else "RANGE"),
                        H_seconds=300,
                        sigma_clock_bps=10 + 10 * j,
                        fold_id=f"S{i // 5}",
                        price_source="SYNTHETIC",
                    )
                )
    return (
        pd.DataFrame(records),
        pd.DataFrame(
            {
                "session_date": dates.strftime("%Y-%m-%d"),
                "fold_id": [f"S{i // 5}" for i in range(len(dates))],
            }
        ),
        {},
    )


def baseline(root, cfg):
    records = []
    hashes = {}
    dates = {}
    for s in cfg["instruments"]:
        p = clock.out6(Path("."),s)/"audit/test_fills.csv"
        if not (root / p).exists():
            raise FileNotFoundError(f"Missing baseline fills: {p}")
        # No fallback to old Volatility ledgers. Every ticker must supply its own proof.
        proof_file = p.with_name("test_proof.json")
        manifest = p.parent.parent / "manifest.json"
        meta = json.loads((root / manifest).read_text(encoding="utf-8"))
        clock.require(meta, manifest)
        proof = json.loads((root / proof_file).read_text(encoding="utf-8"))
        clock.require(proof, proof_file)
        if (proof["ticker"] != s or proof["period"] != "test" or proof["cost"] != 6
                or proof["run_id"] != meta["run_id"] or meta["selected_trial"] is None
                or proof["selected_trial"] != meta["selected_trial"]
                or proof["sha256"] != digest(root / p)):
            raise ValueError(f"{s} — неверный источник исполнений")
        for f in (manifest, proof_file):
            hashes[f.as_posix()] = digest(root / f)
        d = pd.read_csv(root / p)
        if d.empty:
            raise ValueError(f"{s} — пустой журнал")
        if meta.get("ticker") != s:
            raise ValueError("Неверный тикер в manifest")
        d["ts"] = pd.to_datetime(d.ts, utc=True, format="mixed")
        if not d.ts.is_monotonic_increasing:
            raise ValueError(f"{s} — нарушен порядок исполнений")
        hashes[p.as_posix()] = digest(root / p)
        dates[s] = set(d.day)
        for day, part in d.groupby("day"):
            q = 0.0
            for row in part.itertuples():
                if not np.isclose(row.qty_before, q):
                    raise ValueError(f"{s}: non-contiguous fills")
                old = int(np.sign(q))
                q = row.qty_after
                new = int(np.sign(q))
                act = (
                    "HOLD"
                    if old == new
                    else "CLOSE"
                    if new == 0
                    else "REVERSE"
                    if old
                    else "OPEN_LONG"
                    if new > 0
                    else "OPEN_SHORT"
                )
                ts = int(pd.Timestamp(row.ts).value)
                cutoff, actual, price, rule = proof["exits"][str(day)]
                at = pd.Timestamp(cutoff).value
                if row.reason == "day_end":
                    if not (at <= ts == pd.Timestamp(actual).value and q == 0 and np.isclose(price,row.price,rtol=1e-10)):
                        raise clock.MissingClose(f"{s} {day} — недопустимое закрытие")
                elif ts >= at:
                    raise clock.MissingClose(f"{s} {day} — сделка после отсечки")
                records.append(
                    dict(
                        event_id=f"{s}-{ts}-0",
                        instrument=s,
                        session_date=day,
                        decision_ts_ns=ts,
                        available_ts_ns=ts,
                        price_observed=row.price,
                        action=act,
                        desired_side=new,
                        allow_new_risk=True,
                        regime_id="UNKNOWN",
                        fold_id="legacy_test",
                        price_source="HISTORICAL_FILL_PROXY",
                    )
                )
            if q:
                raise ValueError("baseline requires flat end of day")
    common = set.intersection(*dates.values())
    if not common:
        raise ValueError("no shared days")
    d = pd.DataFrame(records)
    cal = pd.DataFrame(
        {"session_date": sorted(set.union(*dates.values())), "fold_id": "legacy_test"}
    )
    cal["included"] = cal.session_date.isin(common)
    return d, cal, hashes


def table(path):
    return (
        pd.read_parquet(path)
        if path.suffix.lower() == ".parquet"
        else pd.read_csv(path, keep_default_na=False, na_values=[""])
    )


def flag(x):
    if str(x).lower() not in {"true", "false", "0", "1"}:
        raise ValueError(f"bad bool {x}")
    return str(x).lower() in {"true", "1"}


def prepare(d, cal, cfg):
    required = {
        "event_id",
        "instrument",
        "session_date",
        "decision_ts_ns",
        "available_ts_ns",
        "price_observed",
        "action",
        "desired_side",
        "allow_new_risk",
        "fold_id",
    }
    if required - set(d):
        raise ValueError(f"missing events fields {sorted(required - set(d))}")
    if not {"session_date", "fold_id"} <= set(cal):
        raise ValueError("calendar requires session_date, fold_id")
    if (
        d.empty
        or d[list(required - {"price_observed"})].isna().any().any()
        or d.event_id.duplicated().any()
    ):
        raise ValueError("empty, incomplete or duplicate events")
    for c in ("decision_ts_ns", "available_ts_ns", "desired_side"):
        if not pd.api.types.is_integer_dtype(d[c]):
            raise ValueError(f"use integer {c}, no floats")
    if set(d.instrument) - set(cfg["instruments"]):
        raise ValueError("unknown ticker")
    cal = cal.copy()
    d = d.copy()
    for frame in (cal, d):
        if frame.fold_id.isna().any():
            raise ValueError("missing fold")
        frame["session_date"] = pd.to_datetime(frame.session_date).dt.strftime(
            "%Y-%m-%d"
        )
        frame["fold_id"] = frame.fold_id.astype(str)
    if (
        cal.session_date.duplicated().any()
        or not cal.session_date.is_monotonic_increasing
    ):
        raise ValueError("calendar not sorted/unique")
    if cal.fold_id[cal.fold_id.ne(cal.fold_id.shift())].duplicated().any():
        raise ValueError("folds must be contiguous")
    if (
        not d.session_date.map(cal.set_index("session_date").fold_id)
        .eq(d.fold_id)
        .all()
    ):
        raise ValueError("day or fold outside calendar")
    d["clock"] = d[["decision_ts_ns", "available_ts_ns"]].max(axis=1)
    if (
        not pd.to_datetime(d.clock, unit="ns", utc=True)
        .dt.tz_convert("Europe/Moscow")
        .dt.strftime("%Y-%m-%d")
        .eq(d.session_date)
        .all()
    ):
        raise ValueError("session_date must be MSK at availability")
    if d.duplicated(["instrument", "clock"]).any():
        raise ValueError(
            "resolve multiple actions for one ticker at one timestamp upstream"
        )
    symbols = list(cfg["instruments"])
    coverage = (
        d.groupby(["session_date", "instrument"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=cal.session_date, columns=symbols, fill_value=0)
    )
    coverage["missing"] = coverage.apply(lambda x: ",".join(x.index[x == 0]), axis=1)
    coverage["included"] = (
        cal.set_index("session_date")["included"].map(flag)
        if "included" in cal
        else True
    )
    coverage["fold_id"] = cal.set_index("session_date").fold_id
    d = d[d.session_date.isin(coverage.index[coverage.included])].sort_values(
        ["clock", "instrument"]
    )
    if d.empty:
        raise ValueError("no events on included dates")

    def parse():
        fields = set(Event.__dataclass_fields__)
        for row in d[list(fields.intersection(d.columns))].itertuples(index=False):
            v = {k: x for k, x in row._asdict().items() if pd.notna(x)}
            v.setdefault("price_observed", None)
            for key in ("volume_lots", "reduce_lots"):
                if key in v:
                    if int(v[key]) != v[key]:
                        raise ValueError(key)
                    v[key] = int(v[key])
            for key in ("risk_forced", "allow_new_risk"):
                if key in v:
                    v[key] = flag(v[key])
            for key in ("event_id", "regime_id"):
                if key in v:
                    v[key] = str(v[key])
            yield Event(**v)

    batches = [list(g) for _, g in groupby(parse(), key=lambda e: e.ts)]
    return batches, coverage.reset_index()


def fixed_units(batches, cost, entry_wait_s=5):
    """Independent shadow. Resize path ignored. Forward labels are released only on exit."""
    active = {}
    rows = []
    fee = cost / 20000.0
    for batch in batches:
        for e in batch:
            s = e.instrument
            p = e.price_observed
            if p is None:
                if s in active and (
                    e.risk_forced or e.action in {"CLOSE", "FLAT", "REVERSE"}
                ):
                    active[s]["unresolved"] = True
                continue
            forced = e.risk_forced or active.get(s, {}).get("unresolved", False)
            if s in active and (forced or e.action in {"CLOSE", "FLAT", "REVERSE"}):
                o = active.pop(s)
                r = (o["side"] * (p - o["price"]) - fee * (p + o["price"])) / o["price"]
                rows.append(
                    o
                    | dict(
                        exit_id=e.event_id,
                        exit_ts_ns=e.ts,
                        exit_price=p,
                        r=r,
                        fold_id=e.fold_id,
                    )
                )
            if (
                not forced
                and s not in active
                and e.ts - e.decision_ts_ns <= entry_wait_s * 1e9
                and e.allow_new_risk
                and e.action in {*OPEN, "REVERSE"}
            ):
                active[s] = dict(
                    instrument=s,
                    entry_id=e.event_id,
                    entry_ts_ns=e.ts,
                    price=p,
                    side=OPEN.get(e.action, e.desired_side),
                    regime_id=e.regime_id,
                )
    return rows
