"""Volatility Mark 4. Local research entry point. User choices live in notebook cell 1."""

import heapq
import itertools
import json
import os
from uuid import uuid4

import numpy as np
import pandas as pd
from src.agents.executor.features import normalize, merge
from src.agents.executor.sizing import PaperPosition
from .mark4_engine import Engine, MS, NS, cutoff_ns
from .mark4_audit import (
    ROOT,
    STEPS,
    NAMES,
    check,
    clock,
    tf,
    context,
    resolve,
    historical,
    rebuild,
    money,
)
from .mark4_report import Report


def tape(root, b, out):
    """Recreate Mark 7 canonical arrays while keeping trade IDs. No implicit symbol substitution."""
    s, c = b["s"], b["c"]
    if s == "SYN":
        raw = tf.raw_for(s, c)
        return raw, {day: np.arange(len(v[0])) for day, v in raw.items()}
    parts = {}
    for f in sorted((root / "data/realtime" / s).glob("*/trades.parquet")):
        data = pd.read_parquet(f)
        for k in data.columns:
            if k.lower() in ("secid", "ticker", "symbol", "instrument"):
                check(
                    set(data[k].dropna().astype(str).str.strip().str.upper()) <= {s},
                    "symbol",
                    file=str(f),
                )
        z = normalize(data)
        if len(z) != len(data):
            # Keep a per-source rejection trail only where normalization discarded rows.
            a = data.copy()
            a.columns = a.columns.str.lower()
            number = "tradeno" if "tradeno" in a else "trade_id"
            ids = pd.to_numeric(a[number], errors="coerce")
            missing = ~ids.isin(z.tradeno)
            for i in np.flatnonzero(missing):
                out.log.append(
                    dict(
                        stage="excluded",
                        path=str(f),
                        row=int(i),
                        reason="bad fields or missing TRADENO",
                        instrument=s,
                    )
                )
            out.log.append(
                dict(
                    stage="normalize",
                    path=str(f),
                    instrument=s,
                    expected=len(data),
                    accepted=len(z),
                    invalid=int(missing.sum()),
                    duplicates=int(len(data) - len(z) - missing.sum()),
                )
            )
        for day, g in z[z.day.le(c["development_end"])].groupby("day", sort=False):
            parts.setdefault(str(day), []).append(g)
    raw = {}
    numbers = {}
    for d, groups in sorted(parts.items()):
        z = merge(groups)
        n = sum(map(len, groups))
        raw[d] = tuple(
            z[k].to_numpy(dtype=t)
            for k, t in [("t", np.int64), ("price", float), ("quantity", float), ("s", np.int8)]
        )
        numbers[d] = z.tradeno.to_numpy()
        out.log.append(
            dict(
                stage="raw",
                instrument=s,
                day=d,
                expected=n,
                accepted=len(z),
                duplicates=n - len(z),
                lost=0,
            )
        )
    return raw, numbers


def packets(b, numbers, opt, out):
    s = b["s"]
    record = None
    if opt["recordings"].get(s):
        record = pd.read_parquet(ROOT / opt["recordings"][s])
        check(
            record.instrument.eq(s).all()
            and record.received_ns.dtype == "int64"
            and record.t.dtype == "int64"
            and record.complete.dtype == bool,
            "recording schema",
            symbol=s,
        )
    b["feed"] = {}
    out.ctx = context(b)
    for day in b["days"]:
        t, p, q, side = b["raw"][day]
        z = pd.DataFrame(dict(t=t, price=p, quantity=q, s=side, tradeno=numbers[day]))
        z["received_ns"] = z.t + opt["receive_ms"] * MS
        z["complete"] = False
        if record is not None:
            a = record[record.day.eq(day)].reset_index(drop=True)
            check(
                not a.tradeno.isna().any()
                and a.received_ns.is_monotonic_increasing
                and a.received_ns.ge(a.t).all(),
                "receive order",
                day=day,
            )
            cols = ["t", "price", "quantity", "s", "tradeno"]
            # A re-ordered or incomplete record cannot be coupled to forecasts computed on sorted future data.
            pd.testing.assert_frame_equal(
                z[cols],
                a[cols].drop_duplicates().reset_index(drop=True),
                check_dtype=False,
                check_exact=True,
            )
            z = a[cols + ["received_ns", "complete"]].copy()
            unique = z.drop_duplicates("tradeno")
            check(
                not (unique.complete & unique.t.duplicated(keep="last")).any(), "premature seal", day=day
            )
            for col in ("calc_ms", "gate_ms", "send_ms"):
                if col in a:
                    check(a[col].dtype.kind in "iu" and a[col].ge(0).all(), col)
                    z[col] = a[col]
        check((z.received_ns < cutoff_ns(day, "00:00") + 86400 * NS).all(), day)
        sig = b["signals"][b["signals"].session_date.eq(day)].copy()
        for col in ("calc_ms", "gate_ms", "send_ms"):
            if col in z:
                sig[col] = sig.decision_ts_ns.map(z.groupby("t")[col].last())
        sig["policy"] = json.dumps(b["policies"], ensure_ascii=False)
        sig["expires_ns"] = sig.decision_ts_ns + opt["ttl_ms"] * MS
        sig["parent_id"] = (
            s + ":" + day + ":" + sig.decision_ts_ns.map(z.groupby("t").tradeno.last()).astype(str)
        )
        out.put("events", sig.assign(kind="forecast", day=day))
        z["event_id"] = s + ":" + day + ":" + z.tradeno.astype(str)
        duplicate = z.tradeno.duplicated()
        out.put(
            "events",
            z.assign(
                kind="trade",
                day=day,
                instrument=s,
                seq=np.arange(len(z)),
                parent_id="tape",
                status=np.where(duplicate, "duplicate", "accepted"),
            ),
        )
        by = {}
        for r in sig.to_dict("records"):
            by.setdefault(r["decision_ts_ns"], []).append(r)
        b["feed"][day] = (z, by)
        out.latency("receive", (z.received_ns - z.t).to_numpy() / MS)
        out.log.append(
            out.ctx
            | dict(
                stage="observation",
                day=day,
                expected=len(z),
                accepted=len(sig),
                reason="no signal or same timestamp",
                excluded=len(z) - len(sig),
            )
        )
        out.log.append(
            out.ctx
            | dict(
                stage="session",
                day=day,
                observed_close=bool(
                    z.t.min() <= cutoff_ns(day, opt["stop"]) < cutoff_ns(day, opt["close"]) < z.t.max()
                ),
                expected=len(z),
                accepted=len(z) - int(duplicate.sum()),
                duplicates=int(duplicate.sum()),
                lost=0,
                source="recorded" if record is not None else "exchange proxy",
            )
        )


def records(s, packet):
    z, by = packet
    for i, (r, t, key, p, q, side, done) in enumerate(
        z[["received_ns", "t", "tradeno", "price", "quantity", "s", "complete"]].itertuples(
            index=False, name=None
        )
    ):
        yield r, s, i, t, key, p, q, side, done


def scenarios(opt):
    yield "base", {}
    if not opt["stress"]:
        return
    for ms in opt["delays"]:
        yield f"delay_{ms}", dict(calc_ms=ms, send_ms=0, gate_ms=0)
    steps = dict(
        integer=False,
        ttl_ms=86400000,
        vol_ttl_ms=86400000,
        wait_ms=86400000,
        gate_ms=0,
        calc_ms=0,
        send_ms=0,
        spread=0.0,
        slip=0.0,
        participation=0.0,
        reject_every=0,
    )
    yield "00_fraction", steps.copy()
    for n, k in enumerate(
        [
            "integer",
            "ttl_ms",
            "gate_ms",
            "calc_ms",
            "send_ms",
            "spread",
            "slip",
            "participation",
            "reject_every",
        ],
        1,
    ):
        steps[k] = opt[k]
        if k == "ttl_ms":
            steps.update(vol_ttl_ms=opt["vol_ttl_ms"], wait_ms=opt["wait_ms"])
        if k == "participation":
            steps[k] = opt["stress_participation"]
        yield f"{n:02}_{k}", steps.copy()


def frame(rows):
    z = pd.DataFrame(rows)
    for col in z:
        if col.endswith("_ns") or col == "next_timer":
            z[col] = pd.array([a.get(col) for a in rows], dtype="Int64")
    return z


def reconcile(e, expected, signals, received, out):
    st = e.stats
    lost = expected - sum(st[k] for k in ("accepted", "late", "duplicate"))
    out.log.append(
        out.ctx | dict(stage="tape", expected=expected, **st, lost=lost, working=len(e.pending))
    )
    check(lost == 0, "tape count")
    for k, v in e.latency.items():
        out.latency(k, v)
    d = pd.DataFrame(e.daily)
    unfinished = int(d.incomplete.sum())
    out.log.append(
        out.ctx
        | dict(
            stage="signals",
            expected=signals,
            accepted=received,
            unfinished=unfinished,
            lost=signals - received - unfinished,
        )
    )
    check(
        signals == received + unfinished,
        "signals",
        expected=signals,
        received=received,
        unfinished=unfinished,
    )
    f = frame(e.fills)
    cash = e.c["capital"]
    q = {s: 0 for s in e.q}
    counts = {}
    for a in e.fills:
        s = a["instrument"]
        amount = a["delta_lots"] * a["lot_size"] * a["price"]
        fee = abs(amount) * e.c["cost"] / 20000
        cash -= amount + fee
        money(cash, a["cash"], a)
        check(
            abs(a["fee"] - fee) < 1e-8
            and q[s] == a["q_before"]
            and a["filled_ts_ns"] > a["submitted_ts_ns"],
            "fill",
            row=a,
        )
        q[s] += a["delta_lots"]
        check(q[s] == a["q_after"], "position", row=a)
        key = a["order_id"]
        counts[key] = counts.get(key, 0) + a["delta_lots"]
    money(cash, e.cash, "cash")
    money(e.c["capital"] * (1 + d.daily_return).prod(), e.nav(), "compound")
    orders = [{k: v for k, v in o.items() if not k.startswith("_")} for o in e.orders]
    expected_orders = sum(a["result"] in ("submitted", "rejected") for a in e.decisions)
    check(len(orders) == expected_orders, "orders")
    for o in orders:
        check(
            abs(o["confirmed"] - counts.pop(o["order_id"], 0)) < 1e-8
            and abs(o["delta"] - o["confirmed"] - o["remaining"]) < 1e-8,
            "remaining",
            order=o,
        )
    check(not counts, "orphan fill")
    t = frame(e.decisions)
    ep = frame(e.episodes)
    out.stats(d, f, ep, t, e.c["capital"], d.drawdown.min())
    for k, x, n in [
        ("decisions", t, received + sum(1 for r in e.decisions if r.get("gate_ns") is None)),
        ("orders", frame(orders), expected_orders),
        ("fills", f, len({r["fill_id"] for r in e.fills})),
        ("episodes", ep, sum(r["q_after"] == 0 for r in e.fills)),
    ]:
        out.put(k, x)
        out.log.append(out.ctx | dict(stage=k, expected=n, accepted=len(x), lost=n - len(x)))
        check(len(x) == n, k)
    for reason, n in t.result.value_counts().items():
        out.log.append(out.ctx | dict(stage="outcome", reason=reason, accepted=n))
    for status, n in pd.Series([a["status"] for a in orders], dtype="object").value_counts().items():
        out.log.append(out.ctx | dict(stage="order_status", reason=status, accepted=n))


def simulate(blocks, opt, out, portfolio=False):
    ids = {b["s"]: b for b in blocks}
    out.instruments = list(ids)
    common = sorted(set.intersection(*(set(b["days"]) for b in blocks)))
    if not common:
        return
    versions = {s: b["m"]["model_sha256"] for s, b in ids.items()}
    lots = {s: opt["lots"][s] for s in ids}
    for scenario, changes in scenarios(opt):
        for risk in opt["risks"] if scenario == "base" else [opt["risks"][-1]]:
            for cost in opt["costs"] if scenario == "base" else [6]:
                for name in opt["variants"] if scenario == "base" else ["vol_state"]:
                    kw = {s: b["policies"][name] for s, b in ids.items()}
                    ctx = {k: "+".join(context(b)[k] for b in blocks) for k in context(blocks[0])}
                    if portfolio:
                        ctx["scope"] = "portfolio"
                    out.ctx = ctx | dict(
                        variant=name, cost=cost, scenario=scenario, risk_mode=risk, branch="causal"
                    )
                    settings = (
                        opt
                        | changes
                        | dict(
                            variant=name,
                            cost=cost,
                            versions=versions,
                            risk_mode=risk,
                            simulation_id=f"{out.path.name}-{len(out.metrics)}",
                            use_measurements=scenario == "base",
                        )
                    )
                    if risk == "identity":
                        settings.update(gross=1.0, budget=1.0)
                    engine = Engine(lots, settings)
                    expected = signals = received = 0
                    for day in common:
                        engine.start(day, kw)
                        feeds = {s: b["feed"][day] for s, b in ids.items()}
                        expected += sum(len(z) for z, _ in feeds.values())
                        signals += sum(sum(map(len, by.values())) for _, by in feeds.values())
                        for r, s, i, t, key, p, q, side, done in heapq.merge(
                            *(records(s, x) for s, x in feeds.items())
                        ):
                            engine.push(s, t, r, key, p, q, side, feeds[s][1].get(t, ()), done)
                        engine.finish()
                        if any(engine.q.values()):
                            out.log.append(
                                out.ctx
                                | dict(
                                    stage="residual",
                                    day=day,
                                    reason=str(engine.q),
                                    amount=engine.daily[-1]["residual"],
                                )
                            )
                        received += len(engine.processed)
                    reconcile(engine, expected, signals, received, out)


def smoke(opt, out):
    s = "SYN"
    day = "2026-01-05"
    opts = opt | dict(
        variant="unchanged",
        capital=100000,
        cost=0,
        gross=1,
        budget=1,
        send_ms=0,
        spread=0,
        slip=0,
        participation=0,
        reject_every=0,
        integer=True,
        short=True,
        ttl_ms=5000,
        wait_ms=5000,
        stop="20:55",
        close="21:00",
    )
    e = Engine({s: 10}, opts)
    legacy = PaperPosition(100000, 10, 0)
    e.start(day, {s: dict(mode="state", h=30)})
    t = cutoff_ns(day, "10:00")
    e.push(s, t, t, 0, 100, 100, 1)
    rows = []
    for i, w in enumerate([0.6, 0.8, 0.5, 0.5, -0.3, 0]):
        legacy.apply(w, 100, t)
        before = e.q[s]
        e.target(s, dict(event_id=str(i), decision_ts_ns=e.now), w)
        for j in range(2):
            t += MS
            e.push(s, t, t, t, 100, 100, 1)
        rows.append(dict(weight=w, lots=e.q[s], change=e.q[s] - before, legacy_lots=legacy.lots))
    check([f["delta_lots"] for f in e.fills] == [60, 20, -30, -50, -30, 30] and e.nav() == 100000, "H1")
    pd.DataFrame(rows).to_csv(out.path / "synthetic_h1.csv", index=False)
    print("Искусственный пример H1 пройден. Это проверка учёта.")


def run(mode, **opt):
    """No writes to source runs. Fresh output folder even on a failed check."""
    os.environ["JERICHON_EXIT_MODE"] = opt["exit_mode"]
    check(
        all(isinstance(x, int) and x >= 0 for x in opt["delays"])
        and opt["reject_every"] >= 0
        and 0 < opt["stress_participation"] <= 1
        and opt["atol"] >= 0
        and opt["rtol"] >= 0,
        "stress settings",
    )
    check(mode in ("check", "history", "paper") and clock.mode() in clock.MODES, "mode")
    check(
        0 < opt["gross"] <= 1
        and 0 < opt["budget"] <= 1
        and opt["capital"] > 0
        and set(opt["risks"]) <= {"identity", "H1"}
        and opt["risks"]
        and opt["runs"]
        and opt["costs"]
        and set(opt["costs"]) <= {6, 8, 12},
        "limits",
    )
    check(
        all(isinstance(opt[k], int) and opt[k] >= 0 for k in opt if k.endswith("_ms"))
        and 0 <= opt["participation"] <= 1
        and min(opt["spread"], opt["slip"]) >= 0
        and opt["integer"]
        and all(
            s in opt["lots"] and type(opt["lots"][s]) is int and opt["lots"][s] > 0 for s in opt["runs"]
        ),
        "execution",
    )
    check(
        opt["variants"]
        and set(opt["variants"]) <= set(NAMES)
        and len(opt["variants"]) == len(set(opt["variants"]))
        and len(opt["risks"]) == len(set(opt["risks"]))
        and len(opt["costs"]) == len(set(opt["costs"])),
        "variants",
    )
    out = Report(ROOT / "research/volatility/mark_4/results" / (mode + "_" + uuid4().hex[:10]))
    print(out.path)
    all_blocks = []
    error = None
    try:
        smoke(opt, out)
        for s, ids in opt["runs"].items():
            out.ctx = dict(scope=s)
            raw = numbers = None
            found = False
            try:
                for b in resolve(ROOT, s, ids, opt, out.log):
                    found = True
                    out.ctx = context(b)
                    print(
                        s,
                        b["c"]["run_id"],
                        b["rid"],
                        "B",
                        b["fold"],
                        b["days"][0],
                        b["days"][-1],
                        flush=True,
                    )
                    needed = [f for f in b["missing"] if f.suffix not in (".pkl", ".joblib")]
                    if raw is None and not needed:
                        raw, numbers = tape(ROOT, b, out)
                        if raw and set(b["days"]) <= set(raw):
                            check(
                                tf.data.raw_fingerprint(raw) == b["doc"]["raw_sha256"],
                                "raw fingerprint",
                                symbol=s,
                            )
                        else:
                            raw = {}
                    if needed or not raw or any(day not in raw for day in b["days"]):
                        why = (
                            f"Нет полной ленты или файлов модели. Проверьте data/realtime/{s}/{b['days'][0]}/trades.parquet. "
                            + ", ".join(str(x.relative_to(ROOT)) for x in needed)
                            + " "
                            + STEPS
                        )
                        if not any(
                            row.get("scope") == s and row.get("stage") == "missing" for row in out.log
                        ):
                            print(s, clock.mode(), why)
                        out.log.append(out.ctx | dict(stage="missing", reason=why))
                        if mode != "paper":
                            historical(b, opt, out)
                        continue
                    rebuild(b, raw, opt, out)
                    packets(b, numbers, opt, out)
                    if mode != "paper":
                        historical(b, opt, out)
                    if not b["weights"]:
                        print("Проверена только доставка записанных сигналов. Нет весов", b["missing"])
                        if mode == "paper":
                            continue
                    simulate([b], opt, out)
                    if mode == "history" and len(opt["runs"]) > 1:
                        all_blocks.append(
                            {
                                k: b[k]
                                for k in ("days", "s", "policies", "fold", "c", "rid", "feed", "m", "vm")
                            }
                        )
                if not found and not any(
                    x.get("stage") == "FLAT" and x.get("instrument") == s for x in out.log
                ):
                    raise FileNotFoundError(
                        f"{s} — проверьте дату и блок B в {ROOT/'research/tradeflow/mark_8/outputs'}"
                    )
            except FileNotFoundError as ex:
                note = f"{s}, {clock.mode()} • {ex}. {STEPS}"
                print(note)
                out.log.append(dict(instrument=s, stage="missing", reason=note))
        if mode == "history" and len(opt["runs"]) > 1:
            groups = [[b for b in all_blocks if b["s"] == s] for s in opt["runs"]]
            for items in itertools.product(*groups):
                simulate(items, opt | dict(stress=False), out, True)
            if not any(row.get("scope") == "portfolio" for row in out.metrics):
                out.log.append(
                    dict(
                        stage="missing",
                        reason="Портфель не построен. Нет общей проверенной ленты B для всех запрошенных тикеров.",
                    )
                )
    except Exception as ex:
        error = dict(
            context=out.ctx, type=type(ex).__name__, difference=ex.args[0] if ex.args else str(ex)
        )
        raise
    finally:
        out.finish(error, mode, opt)
    return out.path
