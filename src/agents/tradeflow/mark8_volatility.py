"""Optional file adapter to Volatility Mark 3. No change to either model or WF calendar."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .mark8_forecast import data, raw_for, sha
from .mark8_rank import HOME, ROOT, load, save


def export_input(dest, cfg, symbol, output, vol_config):
    plan = load(dest / "fit/plan.json")
    if not plan["chosen"]:
        raise ValueError("FLAT selected, no champion to export")
    trial = plan["chosen"][0]
    split = load(dest / "fit/split.json")
    raw = raw_for(symbol, cfg)
    if data.raw_fingerprint(raw) != split["raw_sha256"]:
        raise ValueError("Trade Flow tape has changed")
    if cfg["cutoff_msk"] != "23:00":
        raise ValueError("Mark 3 uses a 23:00 cutoff")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    snapshots = data.build_base(raw, symbol)[["day", "ts", "price"]].copy()
    snapshots["decision_ts_ns"] = snapshots.pop("ts").astype("int64")
    snapshots = snapshots.rename(columns={"day": "session_date", "price": "price_observed"})
    snapshots["event_id"] = symbol + ":" + snapshots.decision_ts_ns.astype(str) + ":0"
    # Session boundary applied identically to train and validation in the adapter.
    cutoff = (
        pd.to_datetime(snapshots.session_date + " 23:00").dt.tz_localize("Europe/Moscow").astype("int64")
    )
    snapshots = snapshots[snapshots.decision_ts_ns < cutoff].copy()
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
        ts = pd.Timestamp(day + " 23:00", tz="Europe/Moscow").value
        end = int(t.searchsorted(ts)) + 1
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
        if (
            pol["mode"] not in ("close_only", "reverse", "utility")
            or pol.get("stop_bps")
            or pol.get("take_bps")
        ):
            raise ValueError("Mark 3 cannot reproduce this policy. No substitution.")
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
        "development_end": cfg["development_end"],
        "folds": records,
        "tape": tape,
        "raw_sha256": split["raw_sha256"],
        "synthetic": symbol == "SYN",
    }
    target = output / "vol_input.json"
    save(target, doc)
    options = load(vol_config)
    try:
        relative = target.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        relative = str(target.resolve())
    options.update(input=relative, ticker=symbol, capital=cfg["capital"])
    save(output / "vol_config.json", options)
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
    trial = load(dest / "fit/plan.json")["chosen"][0]
    state = load(dest / "state/manifest.json")
    if state["run_id"] != cfg["run_id"] or document["raw_sha256"] != state["raw_hash"]:
        raise ValueError("Wrong Mark 8 state lock")
    joint = output / vol_id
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
        target.parent.mkdir(exist_ok=False, parents=True)
        gate.to_parquet(target, index=False, compression="zstd")
        digests[fold] = sha(target)
    table = compare(symbol, cfg | {"gate_dir": str(gates.resolve())}, dest, "state", joint=joint)
    save(
        joint / "integration.json",
        {
            "tf_run": cfg["run_id"],
            "vol_run": vol_id,
            "trial": trial,
            "gate_sha256": digests,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--symbol", default="GAZP")
    parser.add_argument("--vol-id", help="Volatility Mark 3 full run after export")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or not args.run_id.startswith(("full_", "smoke_")):
        raise ValueError("Expected a complete full or smoke TF run")
    parent = HOME / "outputs" / args.run_id
    cfg = load(parent / "run.json")
    if args.symbol not in cfg["tickers"] or load(parent / "selection.json")[args.symbol] != "ready":
        raise ValueError("No matching TF run")
    dest = parent / args.symbol
    output = dest / "volatility"
    if args.vol_id:
        joint_run(dest, cfg, args.symbol, output, args.vol_id)
        print(output / args.vol_id / "replay/comparison.csv")
    else:
        opt = ROOT / "research/volatility/mark_3/config.json"
        if not opt.is_file():
            raise FileNotFoundError("Install the optional Volatility Mark 3 package first")
        export_input(dest, cfg, args.symbol, output, opt)
        print(
            'python -m src.agents.volatility.mark3_run --mode full --config "'
            + str((output / "vol_config.json").relative_to(ROOT))
            + '"'
        )


if __name__ == "__main__":
    main()
