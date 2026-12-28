"""Optional file adapter to Volatility Mark 3. No change to either model or WF calendar."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .mark8_forecast import data, raw_for, sha
from .mark8_rank import HOME, ROOT, load, save


def export_input(dest, cfg, symbol, output):
    plan = load(dest / "fit/plan.json")
    if not plan["chosen"]:
        raise ValueError("FLAT selected, no champion to export")
    trial = plan["chosen"][0]
    split = load(dest / "fit/split.json")
    data.clock.require(split, dest)
    raw = raw_for(symbol, cfg)
    if data.raw_fingerprint(raw) != split["raw_sha256"]:
        raise ValueError("Trade Flow tape has changed")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    snapshots = data.build_base(raw, symbol)[["day", "ts", "price"]].copy()
    snapshots["decision_ts_ns"] = snapshots.pop("ts").to_numpy(dtype="datetime64[ns]").astype("int64")
    snapshots = snapshots.rename(columns={"day": "session_date", "price": "price_observed"})
    snapshots["event_id"] = symbol + ":" + snapshots.decision_ts_ns.astype(str) + ":0"
    # Session boundary applied identically to train and validation in the adapter.
    limits = {d: data.clock.plan(d, *raw[d][:2]).at for d in snapshots.session_date.unique()}
    snapshots = snapshots[snapshots.decision_ts_ns < snapshots.session_date.map(limits)].copy()
    for col in ("available_ts_ns", "exchange_ts_ns", "received_ts_ns"):
        snapshots[col] = snapshots.decision_ts_ns
    snapshots["ready"] = False
    for col in ("p_down", "p_flat", "p_up", "mu_bps", "signal_scale"):
        snapshots[col] = np.nan
    snapshots["regime_id"] = -1
    dates = sorted({day for fold in split["folds"] for days in fold.values() for day in days})
    tape = {}
    for day in dates:
        if day not in raw:
            continue
        t, p = raw[day][:2]
        end = len(t)  # Keep the final trade for reproducible penultimate indexing.
        tape[day] = "raw/" + day + ".npz"
        np.savez_compressed(output / tape[day], t=t[:end], p=p[:end])
    records = []
    for i, sp in enumerate(split["folds"]):
        fold = dest / f"fit/trial_{trial}/fold_{i}"
        m = load(fold / "manifest.json")
        identity = (symbol, trial, i, sp, cfg["run_id"], split["raw_sha256"])
        if identity != tuple(
            m[k] for k in ("instrument", "trial", "fold_id", "split", "run_id", "raw_sha256")
        ):
            raise ValueError("Fold metadata mismatch")
        pol = m["policy"]
        if pol["mode"] not in ("close_only","reverse","utility","timed","active","latest","flat"):
            raise ValueError(f"Неизвестная политика {pol['mode']}")
        train = snapshots[snapshots.session_date.isin(sp["train"])].copy()
        blocks = [train]
        for role, period in (("A", "validation_a"), ("B", "validation_b")):
            p = fold / f"{role}.parquet"
            if sha(p) != m[role]["sha256"]:
                raise ValueError("Changed " + role + " snapshot")
            tab = pd.read_parquet(p)
            if not (
                tab.model_sha256.eq(m["model_sha256"])
                & tab.session_date.isin(sp[period])
                & tab.split.eq(role)
            ).all():
                raise ValueError("Invalid OOF identities")
            keep = snapshots.loc[snapshots.session_date.isin(sp[period]), "event_id"]
            z = tab.loc[tab.event_id.isin(keep), train.columns]
            if z.event_id.tolist() != keep.tolist():
                raise ValueError("Missing or reordered forecasts")
            blocks.append(z)
        frame = pd.concat(blocks, ignore_index=True)
        for k in (
            "instrument",
            "model_sha256",
            "fold_id",
            "W_trades",
            "H_seconds",
            "source",
            "run_id",
            "feature_version",
            "schema_version",
        ):
            frame[k] = m[k]
        frame["cost_model_id"] = "rt6"
        path = output / f"fold_{i}.parquet"
        frame.to_parquet(path, compression="zstd", index=False)
        records.append(
            {
                "fold_id": i,
                "forecast": path.name,
                "forecast_sha256": sha(path),
                "model_sha256": m["model_sha256"],
                "trained_through": m["training_through"],
                "W_trades": m["W_trades"],
                "H_seconds": m["H_seconds"],
                "lot": m["lot_size"],
                "train": sp["train"],
                "A": sp["validation_a"],
                "B": sp["validation_b"],
                "policy": pol,
                "tf_run_id": cfg["run_id"],
                "tf_trial": trial,
            }
        )
    doc = {
        "instrument": symbol,
        "session_contract": data.clock.contract(),
        "development_end": cfg["development_end"],
        "folds": records,
        "tape": tape,
        "raw_sha256": split["raw_sha256"],
        "synthetic": symbol == "SYN",
    }
    target = output / "vol_input.json"
    save(target, doc)
    return doc


def decision_frame(scores, thresholds, attach, decide):
    """Compile both possible directions. The position policy chooses the actual new side."""
    cfg = thresholds["common"] | thresholds["challenger"]
    if cfg.get("scope") == "reverse_only" or cfg.get("fallback") != "deny":
        raise ValueError("Adapter requires Mark 3 all-entry gate and fallback=deny")
    z = attach(scores.loc[scores.period == "B"], cfg["forecast"])
    if not z.event_id.is_unique or not z.cost_model_id.eq("rt6").all():
        raise ValueError("Bad Volatility scores")
    result = z[
        ["event_id", "decision_ts_ns", "available_ts_ns", "H_seconds", "fold_id", "instrument"]
    ].copy()
    # Readiness of the interface is separate from the two individual trade decisions.
    result["threshold_version"] = cfg["version"]
    result["mode"] = cfg["mode"]
    allow = {-1: [], 1: []}
    why = {-1: [], 1: []}
    for row in z.itertuples(index=False):
        r = row._asdict()
        for direction, name in ((1, "LONG"), (-1, "SHORT")):
            intent = {"event_id": r["event_id"], "action": "OPEN_" + name, "desired_side": direction}
            ans = decide(r, r | {"ready": r["vol_ready"]}, intent, cfg)
            allow[direction].append(ans["allow_new_risk"])
            why[direction].append(ans["reason"])
    for side, name in ((1, "long"), (-1, "short")):
        result["allow_" + name] = allow[side]
        result["why_" + name] = why[side]
    result["ready"] = z.ready & (z.vol_ready if cfg["mode"] not in ("none", "confidence") else True)
    # A consumer without directional support must be conservative.
    result["allow_new_risk"] = result.allow_short & result.allow_long & result.ready
    result["reason"] = np.where(
        (result.why_long == "UNAVAILABLE") & (result.why_short == "UNAVAILABLE"),
        "UNAVAILABLE",
        "by_side",
    )
    return result


def joint_run(dest, cfg, symbol, output, vol_id, *, project=ROOT):
    from src.agents.volatility.mark3_gate import decide
    from src.agents.volatility.mark3_run import attach

    from .mark8_compare import compare

    document = load(output / "vol_input.json")
    if not vol_id.startswith("full_") or Path(vol_id).name != vol_id:
        raise ValueError("Expected Volatility full run ID")
    models = project / "models/mark_8/volatility" / symbol / vol_id
    results = project / "research/volatility/mark_3/results" / vol_id
    decision = load(models / "decision.json")
    if decision["run_id"] != vol_id or decision["mode"] != "full":
        raise ValueError("Invalid Volatility run")
    decision["hashes"] = {k.replace(chr(92), "/"): v for k,v in decision["hashes"].items()}
    if document["instrument"]!=symbol or not document["folds"]:
        raise ValueError("Несовпадение инструмента или пустой календарь")
    trial = load(dest / "fit/plan.json")["chosen"][0]
    state = load(dest / "state/manifest.json")
    if state["run_id"] != cfg["run_id"] or document["raw_sha256"] != state["raw_hash"]:
        raise ValueError("Wrong Mark 8 state lock")
    data.clock.require(document, output)
    data.clock.require(cfg, dest)
    data.clock.require(state, dest)
    if state["symbol"]!=symbol or document["instrument"]!=symbol:
        raise ValueError("Разные тикеры")
    cfg = cfg | state.get("stage_parameters",{})
    joint = output / vol_id
    if joint.exists() and not (joint / "integration.json").is_file():
        from uuid import uuid4
        joint.rename(output/(vol_id+"_partial_"+uuid4().hex[:8]))
    finished=(joint/"integration.json").is_file()
    if finished:
        previous=load(joint/"integration.json")
        if previous["tf_run"]!=cfg["run_id"] or previous["vol_run"]!=vol_id or previous["trial"]!=trial:
            raise ValueError("Запуск совместной проверки не соответствует выбранным моделям")
    gates = joint / "gates"
    digests = {}
    splits = load(dest / "fit/split.json")
    if len(document["folds"]) != len(splits["folds"]):
        raise ValueError("Missing integration folds")
    for i, rec in enumerate(document["folds"]):
        fold = f"fold_{i}"
        if (rec["tf_trial"], rec["tf_run_id"], rec["fold_id"]) != (trial, cfg["run_id"], i):
            raise ValueError("Wrong Trade Flow fold")
        for f in ("manifest.json", "thresholds.json"):
            if sha(models / fold / f) != decision["hashes"][fold + "/" + f]:
                raise ValueError("Changed Volatility manifest")
        m = load(models / fold / "manifest.json")
        if m["fold"] != rec | {"development_end": document["development_end"]} or m[
            "threshold_through"
        ] >= min(rec["B"]):
            raise ValueError("Volatility split or training window mismatch")
        if sha(output / rec["forecast"]) != rec["forecast_sha256"]:
            raise ValueError("Changed TF input")
        for day, expected in m["raw_sha256"].items():
            with np.load(output / document["tape"][day], allow_pickle=False) as tape:
                digest = sha256(tape["t"].tobytes() + tape["p"].tobytes()).hexdigest()
            if digest != expected:
                raise ValueError("Changed Volatility tape")
        scores_file = results / fold / "scores.parquet"
        if sha(scores_file) != m["scores_sha256"]:
            raise ValueError("Volatility scores changed")
        scores = pd.read_parquet(scores_file)
        if not (
            scores.model_sha256.eq(rec["model_sha256"])
            & scores.model_id.eq(m["model_sha256"])
            & scores.run_id.eq(cfg["run_id"])
            & scores.instrument.eq(symbol)
            & scores.fold_id.eq(i)
            & scores.H_seconds.eq(rec["H_seconds"])
        ).all():
            raise ValueError("Volatility identity mismatch")
        gate = decision_frame(scores, load(models / fold / "thresholds.json"), attach, decide)
        target = gates / symbol / f"trial_{trial}" / fold / "B.parquet"
        if finished:
            if sha(target)!=previous["gate_sha256"][fold]:
                raise ValueError("Изменена таблица сигналов фильтра")
            pd.testing.assert_frame_equal(pd.read_parquet(target),gate.reset_index(drop=True),check_dtype=False)
        else:
            target.parent.mkdir(exist_ok=False, parents=True)
            gate.to_parquet(target, index=False, compression="zstd")
        digests[fold] = sha(target)
    csv=joint/"replay/comparison.csv"
    if finished:
        if previous.get("comparison_sha256")!=sha(csv) or previous.get("state_sha256")!=sha(dest/"state/comparison.csv"):
            raise ValueError("Изменена итоговая таблица или исходный контроль")
        return pd.read_csv(csv)
    table = compare(symbol, cfg | {"gate_dir": str(gates.resolve())}, dest, "state", joint=joint)
    # Общий контроль при подключении фильтра должен воспроизводиться без изменений.
    def controls(t):
        return t[t.variant.isin(["unchanged","grid_A"])].sort_values(["variant","cost"])[
            ["trial","cost","variant","compounded","worst_dd","episodes","fills","fees","turnover","missing","unresolved"]
        ].reset_index(drop=True)
    control=controls(table)
    if set(control.variant)!={"grid_A","unchanged"} or control.duplicated(["variant","cost"]).any() or any(
            set(g.cost)!=set(cfg["costs"]) for _,g in control.groupby("variant")):
        raise ValueError("Нужны оба контрольных расчёта для всех ставок расходов")
    pd.testing.assert_frame_equal(control,controls(pd.read_csv(dest/"state/comparison.csv")),
                                  check_dtype=False,rtol=1e-9,atol=1e-8)
    if table[["missing","unresolved"]].to_numpy().any():
        raise ValueError("Есть пропуски или незакрытые позиции. Сравнение не подтверждено.")
    save(
        joint / "integration.json",
        {
            "tf_run": cfg["run_id"],
            "vol_run": vol_id,
            "trial": trial,
            "gate_sha256": digests,
            "comparison_sha256": sha(csv),
            "state_sha256": sha(dest/"state/comparison.csv"),
            "synthetic": symbol == "SYN",
            "live": False,
            "selection": "frozen A, matched B",
            "stress": "freeze RT6 gate",
            "variants": {
                "B": "unchanged",
                "C": "vol",
                "D": "grid_A",
                "E": "vol_state",
                "B_ready": "wait_full",
                "D_ready": "ready_state",
            },
        },
    )
    return table


