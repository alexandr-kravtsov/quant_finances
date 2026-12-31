"""Read-only checks of trusted local Mark 8 / Mark 3 outputs. No training."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from src.agents.tradeflow import mark8_forecast as tf, mark8_replay as ref, mark8_volatility as joint
from src.agents.tradeflow.mark8_rank import load, ROOT
from src.tradeflow import session_clock as clock
from .mark3_forecast import features
from .mark3_run import attach
from .mark3_gate import decide

N = 10**9
NAMES = ("unchanged", "vol", "grid_A", "vol_state", "wait_full", "ready_state")
TF = "research/tradeflow/mark_8/outputs"
VOL = "research/volatility/mark_3/results"
STEPS = "Trade Flow 8 → 01_champion_selection.ipynb, 03_stateful_policy.ipynb. Volatility 3 → 01_horizon_forecasts.ipynb, 02_synergy_gate.ipynb (full, JOINT=True)."


def check(ok, stage, **data):
    if not ok:
        raise ValueError(dict(stage=str(stage), **data))


def verify(path, expected, log=None):
    """CSV/JSON hashes were produced on Windows. Only accept an exact signed byte variant."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return
    if path.suffix in (".csv", ".json"):
        lf = data.replace(b"\r\n", b"\n")
        for candidate in (lf, lf.replace(b"\n", b"\r\n")):
            if hashlib.sha256(candidate).hexdigest() == expected:
                if log is not None:
                    log.append(
                        dict(
                            stage="EOL",
                            path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                            reason="LF ↔ CRLF",
                            verified=True,
                        )
                    )
                return
    check(False, "sha256", path=str(path), expected=expected, actual=hashlib.sha256(data).hexdigest())


def same(a, b, cols, opt, name):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    first = min(len(a), len(b))
    field = "length"
    for k in cols:
        check(k in a and k in b, name, missing=k)
        x, y = a[k][:first], b[k][:first]
        if x.dtype.kind == "f" and not k.endswith("_ns"):
            strict = k in (
                "equity",
                "fee",
                "net",
                "fees",
                "final_cash",
                "notional",
                "equity_at_signal",
                "price",
                "daily_return",
                "base_target_weight",
                "delta_lots",
            )
            ok = np.isclose(
                x,
                y,
                atol=1e-8 if strict else opt["atol"],
                rtol=1e-12 if strict else opt["rtol"],
                equal_nan=True,
            )
        else:
            ok = (x.eq(y) | (x.isna() & y.isna())).fillna(False).to_numpy(bool)
        if not ok.all():
            first = int(np.flatnonzero(~ok)[0])
            field = k
    if first < max(len(a), len(b)):

        def window(z):
            return z.iloc[max(0, first - 1) : first + 2].to_dict("records")

        check(False, name, row=first, column=field, expected=window(a), actual=window(b))


def readcsv(p):
    try:
        return pd.read_csv(p, float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def resolve(root, s, ids, opt, log):
    fid, rid = ids
    parent = root / TF
    check(s.isalnum() and all(not x or Path(x).name == x and x not in (".", "..") for x in ids), "ID")
    if not fid or not rid:
        valid = []
        for f in parent.glob("*/" + s + "/fit/plan.json"):
            a = f.parents[2]
            if (fid and fid != a.name) or not (a / "selection.json").is_file():
                continue
            if (
                load(a / "run.json")["session_contract"] != clock.contract()
                or load(a / "selection.json").get(s) != "ready"
            ):
                continue
            if not load(f)["chosen"] and not rid:
                valid.append((a.name, ""))
            for p in (a / s / "volatility").glob("full_*/integration.json"):
                if not rid or p.parent.name == rid:
                    valid.append((a.name, p.parent.name))
        if len(valid) != 1:
            raise FileNotFoundError(f"{parent} / {s}, укажите пару TF_ID и RID. Найдены {valid}")
        fid, rid = valid[0]
    a = parent / fid
    d = a / s
    c = load(a / "run.json")
    check(load(a / "selection.json").get(s) == "ready" and c["run_id"] == fid and s in c["tickers"], a)
    sp = load(d / "fit/split.json")
    state = load(d / "state/manifest.json")
    for x in (sp, state, c):
        clock.require(x, d)
    check(
        state["symbol"] == sp.get("instrument", s) == s
        and state["run_id"] == fid
        and c["lot_sizes"][s] == opt["lots"][s]
        and state["raw_hash"] == sp["raw_sha256"]
        and state["through"] == c["development_end"]
        and c["exit_mode"] == clock.mode(),
        s,
    )
    tf.validate_splits(sp["folds"], c["development_end"])
    plan = load(d / "fit/plan.json")
    if not plan["chosen"]:
        files = list((d / "state").glob("trial_*/fold_*/flat/rt_*/fills.csv"))
        check(files, "Нет журналов FLAT")
        for f in files:
            check(readcsv(f).empty, f)
        log.append(
            dict(
                stage="FLAT",
                instrument=s,
                reason="fit/plan.json — отбор не выбрал активный вариант",
                openings=0,
            )
        )
        return
    trial = plan["chosen"][0]
    v = d / "volatility"
    j = v / rid
    it = load(j / "integration.json")
    doc = load(v / "vol_input.json")
    res = root / VOL / rid
    train = load(res / "training.json")
    for x in (doc, train):
        clock.require(x, v)
    models = root / "models/mark_8/volatility" / s / rid
    decision = load(models / "decision.json")
    check(
        rid.startswith("full_")
        and it["tf_run"] == fid
        and it["vol_run"] == decision["run_id"] == rid
        and decision["mode"] == "full"
        and it["trial"] == trial
        and doc["raw_sha256"] == sp["raw_sha256"]
        and doc["instrument"] == train.get("ticker", s) == s
        and train.get("tf_run_id", fid) == fid
        and len(doc["folds"]) == len(sp["folds"])
        and doc["development_end"] == c["development_end"],
        j,
    )
    if "source_sha" in train:
        check(
            train["input"].replace(chr(92), "/") == (v / "vol_input.json").relative_to(root).as_posix(),
            v,
        )
        verify(v / "vol_input.json", train["source_sha"], log)
    hashes = {k.replace(chr(92), "/"): val for k, val in decision["hashes"].items()}
    verify(j / "replay/comparison.csv", it["comparison_sha256"], log)
    verify(d / "state/comparison.csv", it["state_sha256"], log)
    cfg = c | state.get("stage_parameters", {})
    saved = {
        name: readcsv(j / "replay" / (name + ".csv"))
        for name in ("comparison", "fold_metrics", "days", "all_episodes")
    }
    for i, rec in enumerate(doc["folds"]):
        if opt["fold"] is not None and i != opt["fold"]:
            continue
        days = list(rec["B"])
        if opt["date"]:
            if opt["date"] not in days:
                continue
            days = days[: days.index(opt["date"]) + 1]
        elif opt["first"]:
            days = days[:1]
        fold = f"fold_{i}"
        path = Path(f"trial_{trial}") / fold
        src = d / "fit" / path
        model = models / fold
        for name in ["manifest.json", "thresholds.json"]:
            verify(model / name, hashes[fold + "/" + name], log)
        m = load(src / "manifest.json")
        vm = load(model / "manifest.json")
        clock.require(m, src)
        check(
            rec["tf_trial"] == m["trial"] == trial
            and rec["tf_run_id"] == m["run_id"] == fid
            and rec["fold_id"] == m["fold_id"] == i
            and vm["instrument"] == m["instrument"] == s
            and vm["run_id"] == rid
            and vm["schema_version"] == m["schema_version"] == 1
            and m["feature_version"] == "mark7_flow_ewma60"
            and m["raw_sha256"] == doc["raw_sha256"]
            and m["policy"] == rec["policy"]
            and m["lot_size"] == rec["lot"] == opt["lots"][s]
            and m["H_seconds"] == rec["H_seconds"]
            and m["W_trades"] == rec["W_trades"]
            and m["model_sha256"] == rec["model_sha256"],
            src,
        )
        check(
            vm["params"] == train
            and vm["fold"] == rec | dict(development_end=doc["development_end"])
            and sp["folds"][i]
            == m["split"]
            == dict(train=rec["train"], validation_a=rec["A"], validation_b=rec["B"])
            and m["training_through"]
            == vm["train_through"]
            == rec["trained_through"]
            == max(rec["train"])
            and vm["threshold_through"] == max(rec["A"]) < min(rec["B"]),
            model,
        )
        lock = load(j / "replay" / path / "locked_on_A.json")
        check(
            lock == load(d / "state" / path / "locked_on_A.json")
            and lock["dates"] == rec["A"]
            and lock["forecast_sha256"] == m["A"]["sha256"]
            and lock["winners"] == state["locked_on_A"][str(i)],
            path,
        )
        check(vm["model_sha256"] == hashes[fold + "/train.joblib"], model)
        gate = j / "gates" / s / path / "B.parquet"
        scores = res / fold / "scores.parquet"
        files = {
            src / "model.pkl": m["model_sha256"],
            model / "train.joblib": vm["model_sha256"],
            src / "B.parquet": m["B"]["sha256"],
            src / "A.parquet": m["A"]["sha256"],
            v / rec["forecast"]: rec["forecast_sha256"],
            scores: vm["scores_sha256"],
            gate: it["gate_sha256"][fold],
        }
        missing = []
        for f, h in files.items():
            if f.is_file():
                verify(f, h)
            else:
                missing.append(f)
        base = ref.reference(m["policy"], m["H_seconds"])
        picked = lock["winners"]["grid_A"]["kw"]
        policies = {k: base if k in ("unchanged", "wait_full", "vol") else picked for k in NAMES}
        log.append(
            dict(
                stage="source",
                instrument=s,
                run_id=fid,
                rid=rid,
                fold=i,
                missing=" | ".join(str(x.relative_to(root)) for x in missing),
                selected=trial,
                reason="development B",
                first=days[0],
                last=days[-1],
            )
        )
        yield dict(
            s=s,
            fold=i,
            days=days,
            src=src,
            model=model,
            vm=vm,
            m=m,
            rec=rec,
            doc=doc,
            v=v,
            gate=gate,
            scores=scores,
            folder=j / "replay" / path,
            missing=missing,
            c=cfg,
            rid=rid,
            trial=trial,
            policies=policies,
            saved=saved,
        )
        if opt["first"] or opt["date"]:
            return


def money(a, b, where):
    check(
        abs(a - b) < 0.0001 and abs(round(a, 2) - round(b, 2)) <= 0.010001,
        "cash",
        reference=b,
        reconstructed=a,
        context=where,
    )


def audit_cash(f, ep, days, start, cost, lot):
    """Independent cash flow and mark-to-market reconstruction, including both reversal legs."""
    cash = nav = start
    q = 0
    seen = set()
    closed = []
    last = 0
    for row in days.to_dict("records"):
        day = row["day"]
        money(cash, row["opening_cash"], day)
        check(row["opening_lots"] == q, "opening", day=day)
        group = f[f.day.eq(day)] if len(f) else f
        fees = turn = 0.0
        opening = nav
        n = len(closed)
        for x in group.to_dict("records"):
            delta = x["delta_lots"]
            price = x["price"]
            key = (x["event_id"], x["q_before"], x["q_after"], x["filled_ts_ns"])
            check(
                key not in seen
                and x["filled_ts_ns"] >= last
                and x["filled_ts_ns"] >= x["submitted_ts_ns"] + (x["reason"] == "signal")
                and x["q_before"] == q
                and x["lot_size"] == lot
                and delta != 0
                and (delta > 0) == (x["side"] == "BUY")
                and price > 0,
                "fill",
                state=x,
            )
            last = x["filled_ts_ns"]
            seen.add(key)
            amount = delta * price * lot
            fee = abs(amount) * cost / 20000
            if not q:
                entry = cash
            cash -= amount + fee
            q += delta
            nav = cash + q * price * lot
            check(
                x["q_after"] == q
                and abs(x["fee"] - fee) < 1e-7
                and abs(abs(amount) - x["notional"]) < 1e-6,
                "quantity/fee",
                state=x,
            )
            money(nav, x["equity"], x)
            turn += abs(amount)
            fees += fee
            if not q:
                closed.append(nav - entry)
        check(
            len(group) == row["fills"] and q == row["final_lots"] and len(closed) - n == row["episodes"],
            "daily position",
            state=row,
        )
        if q:
            check(np.isfinite(row["exit_tick_price"]), "unmarked residual", state=row)
            nav = cash + q * lot * row["exit_tick_price"]
        for got, want in [
            (cash, "final_cash"),
            (nav, "equity"),
            (fees, "fees"),
            (turn, "turnover_rub"),
            (nav - opening, "net"),
        ]:
            money(got, row[want], row)
        check(abs(nav / opening - 1 - row["daily_return"]) < 1e-10, "daily return", day=day)
    check(
        len(f) == len(seen)
        and len(ep) == len(closed)
        and np.allclose(closed, ep.net if len(ep) else [], atol=0.0001, rtol=0),
        "episode reconciliation",
    )
    money(start * (1 + days.daily_return).prod(), nav, "compound")
    return nav


def context(b):
    return dict(
        scope=b["s"],
        fold=str(b["fold"]),
        run_id=b["c"]["run_id"],
        rid=b["rid"],
        model_version=b["m"]["model_sha256"],
        vol_version=b["vm"]["model_sha256"],
    )


def historical(b, opt, out):
    """CSV-only accounting is available even when Git did not retain the tape or weights."""
    s, c, days, d, fs = b["s"], b["c"], b["days"], b["folder"], b["saved"]
    stream = ref.sessions(b["pred"], b["raw"], days, c, b["gate_df"]) if "pred" in b else None
    for name in opt["variants"]:
        for cost in opt["costs"]:
            out.ctx = context(b) | dict(
                variant=name,
                cost=cost,
                scenario="Mark8",
                risk_mode="original",
                branch="history" if stream else "csv",
            )

            def subset(key, fold=True):
                table = fs[key]
                if table.empty:
                    return table
                part = table[
                    (table.trial == b["trial"]) & (table.variant == name) & (table.cost == cost)
                ]
                return part[part.fold == b["fold"]] if fold else part

            totals = subset("comparison", False)
            metrics = subset("fold_metrics", False)
            check(len(totals) == 1 and len(metrics) == len(b["doc"]["folds"]), d)
            total = totals.iloc[0]
            check(
                np.isclose((1 + metrics.total_return).prod() - 1, total.compounded, rtol=0, atol=1e-10)
                and metrics.episodes.sum() == total.episodes
                and metrics.fills.sum() == total.fills,
                "comparison.csv",
            )
            money(metrics.fees.sum(), total.fees, "comparison.csv")
            saved = subset("days")
            day = saved[saved.day.isin(days)].copy()
            check(day.day.tolist() == days, "days.csv", expected=days, actual=day.day.tolist())
            ep = subset("all_episodes")
            if len(ep):
                ep = ep[ep.day.isin(days)].reset_index(drop=True)
                check(
                    (
                        ep.instrument.eq(s)
                        & ep.run_id.eq(c["run_id"])
                        & ep.fold_id.eq(b["fold"])
                        & ep.policy_variant.eq(name)
                        & ep.closed
                    ).all(),
                    "episode identity",
                )
            path = d / name / f"rt_{cost:g}"
            f = readcsv(path / "fills.csv")
            if len(f):
                f = f[f.day.isin(days)].copy()
                check(
                    (
                        f.instrument.eq(s)
                        & f.fold_id.eq(b["fold"])
                        & f.run_id.eq(c["run_id"])
                        & f.policy_variant.eq(name)
                        & f.cost_model_id.eq(f"all_in_{cost:g}bps_rt")
                    ).all(),
                    "fills identity",
                    file=str(path),
                )
            capital = c["capital"]
            end = audit_cash(f, ep, day, capital, cost, c["lot_sizes"][s])
            full = len(day) == len(saved)
            fm = subset("fold_metrics").iloc[0]
            if full:
                money(fm.net, end - capital, d.name)
                money(fm.fees, day.fees.sum(), d.name)
                check(
                    abs(end / capital - 1 - fm.total_return) < 1e-10
                    and len(ep) == fm.episodes
                    and len(f) == fm.fills
                    and (not len(ep) or abs((ep.net > 0).mean() - fm.win_rate) < 1e-10),
                    "fold_metrics.csv",
                )
            dd = fm.drawdown if full else np.nan
            trace = path / "action_trace.parquet"
            t = pd.DataFrame()
            if stream:
                r = ref.run(
                    stream,
                    c,
                    b["policies"][name],
                    name,
                    cost,
                    c["lot_sizes"][s],
                    True,
                    name in ("vol", "vol_state"),
                )
                if trace.exists():
                    x = pd.read_parquet(trace)
                    same(x[x.day.isin(days)], r.trace, ref.TRACE, opt, "actions")
                elif b["weights"]:
                    # No published stress trace. Use the original score stream as the control.
                    recorded = ref.sessions(b["recorded_tf"], b["raw"], days, c, b["recorded_gate"])
                    paired = ref.run(
                        recorded,
                        c,
                        b["policies"][name],
                        name,
                        cost,
                        c["lot_sizes"][s],
                        True,
                        name in ("vol", "vol_state"),
                    )
                    same(paired.trace, r.trace, ref.TRACE, opt, "recorded actions")
                for k, frame, old in [("fills", r.fills, f), ("episodes", r.episodes, ep)]:
                    check(
                        len(old) == len(frame), k, expected=len(old), actual=len(frame), path=str(path)
                    )
                    if len(frame):
                        same(old, frame, list(frame.columns), opt, k)
                same(
                    day,
                    r.days,
                    [
                        "day",
                        "daily_return",
                        "net",
                        "fees",
                        "opening_lots",
                        "final_cash",
                        "final_lots",
                        "equity",
                        "fills",
                        "episodes",
                        "unresolved",
                        "denied",
                        "held",
                        "expired",
                    ],
                    opt,
                    "days",
                )
                if full:
                    same(
                        subset("fold_metrics"),
                        pd.DataFrame([r.metrics]),
                        ["total_return", "net", "fees", "fills", "episodes", "drawdown"],
                        opt,
                        "fold_metrics",
                    )
                dd = r.metrics["drawdown"]
                money(end, r.days.equity.iloc[-1], "end equity")
                ready = b["signals"].set_index("event_id").vol_ok
                t = r.trace.assign(vol_ok=r.trace.event_id.map(ready).eq(True))
                t["is_signal"] = t.event_id.isin(ready.index)
                t["target"] = t.q_after
                for row in t[t.result.isin(["expired", "capacity", "lot_rounding"])].itertuples():
                    w = row.base_target_weight
                    if row.action == "REDUCE":
                        held = (
                            row.q_before * row.price_observed * c["lot_sizes"][s] / row.equity_at_signal
                        )
                        target = np.sign(row.q_before) * np.floor(
                            abs(row.q_before) * abs(w / held) + 1e-10
                        )
                    else:
                        target = np.sign(w) * np.floor(
                            abs(w)
                            * row.equity_at_signal
                            * c["entry_budget"]
                            / (row.price_observed * c["lot_sizes"][s])
                        )
                        if row.action == "INCREASE" and abs(target) < abs(row.q_before):
                            target = row.q_before
                    t.loc[row.Index, "target"] = target
                out.put("decisions", t)
                for reason, n in t.result.value_counts().items():
                    out.log.append(out.ctx | dict(stage="reference_outcome", reason=reason, accepted=n))
                out.log.append(
                    out.ctx
                    | dict(
                        stage="reference",
                        expected=sum(len(x.events) for x in stream),
                        accepted=int(t.event_id.isin(ready.index).sum()),
                        trace=trace.exists(),
                        source="rebuilt" if b["weights"] else "recorded",
                    )
                )
            out.log.append(
                out.ctx
                | dict(
                    stage="cash",
                    expected=int(day.fills.sum()),
                    accepted=len(f),
                    lost=0,
                    closed=len(ep),
                    equity=end,
                    verified=True,
                )
            )
            out.put("fills", f)
            out.put("episodes", ep)
            out.stats(day, f, ep, t, capital, dd)


def forecast(frame, raw, vm, models):
    """Batch equivalent of Mark 3 predict_snapshot. Returns all candidates for parity."""
    X = pd.concat(
        [
            features(*raw[d][:2], g.decision_ts_ns.values, vm["horizons"])
            for d, g in frame.groupby("session_date", sort=False)
        ],
        ignore_index=True,
    )[vm["feature_order"]]
    z = frame.reset_index(drop=True).copy()
    z = z.assign(
        period="B",
        cost_model_id="rt6",
        schema_version=1,
        event_choice=vm["event_choice"],
        model_id=vm["model_sha256"],
    )
    for k in ("clock", "event"):
        for name in ("H", "multi"):
            cols, cb = models[k + name]
            z[k + "_" + name] = np.exp(cb.predict(X[cols]))
        cols, med, reg = models[k + "HAR"]
        z[k + "_HAR"] = np.exp(reg.predict(np.log(X[cols].clip(lower=0.01)).fillna(med)))
        ew = X["ew_" + k].values
        z[k + "_EWMA"] = ew
        for name, w in [("blend", vm["weights"][k]), ("equal", 0.5)]:
            z[k + "_" + name] = w * z[k + "_multi"] + (1 - w) * ew
    for k in ("p_long", "p_short", "p_move_gt_cost", "efficiency_pred"):
        model = models[k]
        z[k] = (
            model
            if isinstance(model, float)
            else model.predict(X).clip(0, 1) if k == "efficiency_pred" else model.predict_proba(X)[:, 1]
        )
    return z


def labels_before(b, raw, frame):
    rec = b["rec"]
    counts = {}
    for k, nxt in [("train", "A"), ("A", "B")]:
        bound = min(raw[d][0][0] for d in rec[nxt] if d in raw)
        counts[k] = 0
        for day, g in frame[frame.session_date.isin(rec[k])].groupby("session_date"):
            t, p = raw[day][:2]
            d = g.decision_ts_ns.values
            ret, when = tf.data.labels(t, p, d, rec["H_seconds"])
            valid = np.isfinite(ret)
            check((when[valid] < bound).all(), "label leakage", day=day)
            ix = t.searchsorted(d[valid], "right")
            check((when[valid] >= t[ix] + rec["H_seconds"] * N).all(), "H from fill", day=day)
            counts[k] += int(valid.sum())
        check(counts[k] > 0, "unresolved labels", part=k)
    return counts


def rebuild(b, raw, opt, out):
    """Reconstruct score columns independently of the original forecast, then compare."""
    s, rec, vm, src, model = b["s"], b["rec"], b["vm"], b["src"], b["model"]
    days = b["days"]
    check(set(days) <= set(raw), "missing B", days=sorted(set(days) - set(raw)))
    for day, digest in vm["raw_sha256"].items():
        t, p = raw[day][:2]
        check(hashlib.sha256(t.tobytes() + p.tobytes()).hexdigest() == digest, "tape", day=day)
        file = b["v"] / b["doc"]["tape"][day]
        if file.exists():
            with np.load(file, allow_pickle=False) as tape:
                check(
                    np.array_equal(tape["t"], t) and np.array_equal(tape["p"], p),
                    "exported tape",
                    day=day,
                )
    frame = pd.read_parquet(b["v"] / rec["forecast"])
    counts = labels_before(b, raw, frame)
    ref_tf = pd.read_parquet(src / "B.parquet")
    check(
        ref_tf.session_date.isin(rec["B"]).all()
        and ref_tf.split.eq("B").all()
        and ref_tf.model_sha256.eq(rec["model_sha256"]).all()
        and ref_tf.instrument.eq(s).all()
        and ref_tf.event_id.is_unique,
        "TF identity",
    )
    ref_tf = ref_tf[ref_tf.session_date.isin(days)].reset_index(drop=True)
    check(set(ref_tf.session_date) == set(days), "incomplete B", dates=days)
    scores = pd.read_parquet(b["scores"])
    check(
        (
            scores.instrument.eq(s)
            & scores.fold_id.eq(b["fold"])
            & scores.H_seconds.eq(rec["H_seconds"])
            & scores.run_id.eq(rec["tf_run_id"])
            & scores.model_id.eq(vm["model_sha256"])
            & scores.model_sha256.eq(rec["model_sha256"])
        ).all(),
        "scores identity",
    )
    scores = scores[scores.session_date.isin(days)].reset_index(drop=True)
    old = pd.read_parquet(b["gate"])
    old = old[old.event_id.isin(scores.event_id)].reset_index(drop=True)
    thresholds = load(model / "thresholds.json")
    have = not b["missing"]
    pred = ref_tf
    z = scores
    if have:
        # Mark 7 uses five preceding sessions. Include the same historical context for the prefix.
        prev = [d for d in sorted(raw) if d < days[0] and len(raw[d][0]) >= 25]
        history = {d: raw[d] for d in prev[-5:] + days}
        pred = tf.score_bundle(src, history)
        pred = pred[pred.session_date.isin(days)].reset_index(drop=True).assign(split="B")
        same(ref_tf, pred, ref_tf.columns, opt, "Trade Flow")
        weights = joblib.load(model / "train.joblib")
        z = forecast(pred, raw, vm, weights)
        short = pred[pred.session_date.eq(days[0])]
        boundary = int(short.decision_ts_ns.iloc[len(short) // 2])
        ix = int(raw[days[0]][0].searchsorted(boundary, "right"))
        prefix = {k: v for k, v in history.items() if k < days[0]}
        prefix[days[0]] = tuple(a[:ix] for a in raw[days[0]])
        early = tf.score_bundle(src, prefix)
        early = early[early.session_date.eq(days[0])].reset_index(drop=True).assign(split="B")
        same(short[short.decision_ts_ns <= boundary], early, pred.columns, opt, "prefix TF")
        partial = forecast(early, prefix, vm, weights)
        same(z[z.decision_ts_ns <= boundary], partial, z.columns, opt, "prefix volatility")
    aligned = z[z.event_id.isin(scores.event_id)]
    same(scores, aligned, scores.columns, opt, "volatility")
    same(
        scores,
        pred[pred.event_id.isin(scores.event_id)],
        [
            "event_id",
            "decision_ts_ns",
            "ready",
            "p_up",
            "p_flat",
            "p_down",
            "mu_bps",
            "signal_scale",
            "price_observed",
        ],
        opt,
        "TF to Volatility",
    )
    gate = joint.decision_frame(aligned, thresholds, attach, decide)
    same(old, gate, gate.columns, opt, "gate")
    # Retrospective session cutoff must NOT control availability in clock-driven replay.
    live = joint.decision_frame(z, thresholds, attach, decide)
    if have:
        pre = joint.decision_frame(partial, thresholds, attach, decide)
        same(live[live.decision_ts_ns <= boundary], pre, pre.columns, opt, "prefix gate")
    extra = attach(z, thresholds["challenger"]["forecast"])
    signals = pred.merge(
        live.drop(
            columns=["decision_ts_ns", "instrument", "H_seconds", "fold_id", "available_ts_ns"]
        ).rename(columns={"ready": "vol_ok"}),
        how="left",
        on="event_id",
        validate="1:1",
    ).merge(
        extra[
            [
                "event_id",
                "sigma_clock_bps",
                "sigma_event_bps",
                "p_long",
                "p_short",
                "p_move_gt_cost",
                "efficiency_pred",
                "model_id",
            ]
        ],
        how="left",
        on="event_id",
        validate="1:1",
    )
    signals["vol_ok"] = signals.vol_ok.eq(True)
    b.update(
        pred=pred,
        recorded_tf=ref_tf,
        recorded_gate=old,
        gate_df=gate,
        signals=signals,
        weights=have,
        raw=raw,
    )
    out.log.append(
        context(b)
        | dict(
            stage="forecast",
            expected=len(ref_tf),
            accepted=len(pred),
            lost=0,
            unavailable=1 - signals.vol_ok.mean(),
            warmup=int((~signals.ready).sum()),
            weights=have,
            train_labels=counts["train"],
            A_labels=counts["A"],
            prefix=have,
        )
    )
