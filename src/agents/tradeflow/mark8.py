"""JERICHON Trade Flow Mark 8. Local research only. Never sends orders."""

from src.tradeflow import session_clock as clock
import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .mark8_rank import HOME, ROOT, load, save
from .mark8_reports import historical


def config(mode, symbols, config_file, tune):
    c = load(config_file or HOME / "config.json")
    c.update(exit_mode=clock.mode(),session_contract=clock.contract(),cutoff_msk=clock.setting(),require_resolved_A=True)
    if mode == "smoke":
        c.update(
            tickers=["SYN"],
            min_fills=1,
            min_days=1,
            min_episodes=1,
            min_retention=0,
            gate_dir=None,
            max_dd=0.9,
            minimum_train_sessions=4,
        )
    elif symbols:
        if not set(symbols) <= set(c["tickers"]):
            raise ValueError("Use configured tickers only")
        c["tickers"] = list(dict.fromkeys(symbols))
    if tune is not None:
        c["paired_search"] = tune
    if (
        not c["tickers"]
        or not 0 < c["entry_budget"] <= 1
        or c["capital"] != 1000000
        or not {6, 8, 12} <= set(c["costs"])
        or len(c["costs"]) != len(set(c["costs"]))
        or min(c["costs"]) < 0
    ):
        raise ValueError("Invalid risk, universe or cost settings")
    # Архив 26.12 включает 15 декабря. Граница общая с Mark 7, за ней данные не открываем.
    from datetime import date
    if date.fromisoformat(c["development_end"]) > date(2026,12,20):
        raise ValueError("История исследования ограничена 20.12.2026. Сохраните следующие дни для проверки.")
    if mode=="full":
        from .mark8_rank import source
        c["wf_runs"]=dict(c["wf_runs"])
        c["wf_inputs"]={}
        for symbol in c["tickers"]:
            parent=source(symbol,c)
            if parent is not None:
                c["wf_runs"][symbol]=parent.name
                c["wf_inputs"][symbol]={name:clock.digest(parent/name) for name in
                    ("config.json","selection.json","trials.csv","folds.csv") if (parent/name).is_file()}
    c["mode"] = mode
    return c


def signature(c):
    sources = sorted(Path(__file__).parent.glob("mark8*.py"))
    sources.extend(
        [ROOT / f"src/tradeflow/mark7_{x}.py" for x in ("data", "execution", "regimes", "selection")]
    )
    sources.extend(
        [ROOT / "src/agents/executor/features.py", HOME.parent / "mark_6/execution_core_mark_6_4.py"]
    )
    sources.append(Path(clock.__file__))
    h = hashlib.sha256(json.dumps(c, sort_keys=True).encode())
    for file in sources:
        h.update(file.read_bytes())
    return h.hexdigest()


def select(dest, c, symbol):
    loc = dest / symbol
    if symbol != "SYN":
        historical(symbol, c, loc / "offline")
    if c["mode"] == "offline":
        return "offline"
    if symbol != "SYN" and not any((ROOT / "data/realtime" / symbol).glob("*/trades.parquet")):
        save(
            loc / "missing.json",
            {
                "reason": "No raw trades",
                "expected": f"data/realtime/{symbol}/<date>/trades.parquet",
                "mode": "offline only",
            },
        )
        return "no_raw"
    from .mark8_forecast import freeze, train

    train(symbol, c, loc)
    model_root = ROOT / "models/mark_8/tradeflow" / c["run_id"] / symbol
    freeze(loc, model_root, c)
    return "ready"


def run(mode="auto", stage="all", symbols=None, config_file=None, tune=None, run_id=None):
    """Notebook stages can reuse an immutable forecast run. CLI all always starts fresh."""
    if stage not in ("all", "selection", "time", "state"):
        raise ValueError("Invalid stage")
    if mode == "auto":
        cfg = load(config_file or HOME / "config.json")
        mode = (
            "full"
            if any(
                any((ROOT / "data/realtime" / s).glob("*/trades.parquet"))
                for s in (symbols or cfg["tickers"])
            )
            else "offline"
        )
    if mode not in ("smoke", "offline", "full"):
        raise ValueError("Bad mode")
    c = config(mode, symbols, config_file, tune)
    key = signature(c)
    parent = HOME / "outputs"
    parent.mkdir(exist_ok=True)
    dest = None
    if run_id:
        if (
            stage not in ("time", "state")
            or Path(run_id).name != run_id
            or not run_id.startswith(mode + "_")
        ):
            raise ValueError("Use an existing run identifier with time/state")
        dest = parent / run_id
        if load(dest / "run.json")["signature"] != key:
            raise ValueError("Config or code differs")
        if not (dest / "selection.json").exists():
            raise ValueError("Selection incomplete")
    elif stage in ("time", "state"):
        for old in sorted(parent.glob(mode + "_*/selection.json"), reverse=True):
            if ((old.parent / "run.json").exists() and load(old.parent / "run.json").get("signature")==key
                    and all(v=="ready" or mode=="offline" for v in load(old).values())):
                dest = old.parent
                break
    if dest is None and stage in ("time","state"):
        raise FileNotFoundError("Нет завершённого 01 Mark 8 с тем же тикером, настройками и отбором Mark 7. "
                                "Сначала выполните 01_champion_selection.ipynb.")
    if dest is None:
        run_id = mode + "_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        c.update(run_id=run_id, signature=key)
        dest = parent / run_id
        dest.mkdir(exist_ok=False)
        save(dest / "run.json", c)
        statuses = {}
        for symbol in c["tickers"]:
            print(f"[{run_id}] {symbol}", flush=True)
            try:
                statuses[symbol] = select(dest, c, symbol)
            except Exception as exc:
                save(dest / symbol / "error.json", {"error": str(exc), "kind": type(exc).__name__})
                statuses[symbol] = "error"
                if len(c["tickers"]) == 1:
                    raise
                print(f"{symbol}: {exc}", flush=True)
        save(dest / "selection.json", statuses)
    else:
        c = load(dest / "run.json")
        statuses = load(dest / "selection.json")
    for section in ("time", "state"):
        if stage not in ("all", section):
            continue
        for symbol, status in statuses.items():
            if status != "ready":
                continue
            if (dest / symbol / section / "manifest.json").exists():
                continue
            if (dest / symbol / section).exists():
                raise RuntimeError("Partial run: start a new selection")
            from .mark8_compare import compare

            compare(symbol, c, dest / symbol, section)
    print(dest, statuses)
    if "error" in statuses.values():
        raise RuntimeError("Incomplete run; see ticker error.json")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["auto", "smoke", "full", "offline"], default="auto")
    parser.add_argument("--stage", choices=["selection", "time", "state", "all"], default="all")
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--config", dest="config_file")
    parser.add_argument("--tune", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--run-id")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
