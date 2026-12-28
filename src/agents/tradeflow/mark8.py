"""JERICHON Trade Flow Mark 8. Local research only. Never sends orders."""

from src.tradeflow import session_clock as clock
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .mark8_rank import HOME, ROOT, load, save
from .mark8_reports import historical


def prepare(mode, symbols, options):
    from copy import deepcopy
    c = deepcopy(options)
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
    else:
        c["tickers"] = list(dict.fromkeys(symbols))
        for symbol in symbols:
            lot=c["lot_sizes"].get(symbol)
            if type(lot)!=int or lot<1:
                raise ValueError(f"Укажите число бумаг в лоте {symbol} в первой ячейке")
    if c["paired_search"] and not 8 <= c["search_budget"] <= 12:
        raise ValueError("Число попыток парного поиска должно быть от 8 до 12")
    if (
        not c["tickers"]
        or not 0 < c["entry_budget"] <= 1
        or c["capital"] <= 0
        or not {6, 8, 12} <= set(c["costs"])
        or len(c["costs"]) != len(set(c["costs"]))
        or min(c["costs"]) < 0
    ):
        raise ValueError("Проверьте капитал, резерв и затраты в первой ячейке. Включите 6, 8 и 12 б.п.")
    from datetime import date
    date.fromisoformat(c["development_end"])
    if mode=="full":
        from .mark8_rank import source
        c["wf_runs"]=dict(c["wf_runs"])
        c["wf_inputs"]={}
        for symbol in c["tickers"]:
            parent=source(symbol,c)
            if parent is not None:
                c["wf_runs"][symbol]=parent.name
                c["wf_inputs"][symbol]={name:clock.digest(parent/name) for name in
                    ("training.json","config.json","selection.json","trials.csv","folds.csv") if (parent/name).is_file()}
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



def select_notebook(ticker, mode, options, *, missing_search=None):
    """Все параметры берём из текущего ноутбука. Только этап 01 создаёт новый запуск."""
    from .mark8_rank import source, training_record, published
    if mode not in ("smoke","full","offline"):
        raise ValueError("MODE должен быть full, smoke или offline")
    if (ticker == "SYN") != (mode=="smoke"):
        raise ValueError("Для искусственной ленты задайте TICKER = 'SYN' и MODE = 'smoke'")
    prepare(mode,[ticker],options)  # Проверить лот до длительного обучения
    if mode!="smoke":
        if mode=="full" and not any((ROOT/"data/realtime"/ticker).glob("*/trades.parquet")):
            raise FileNotFoundError(f"Нет ленты data/realtime/{ticker}/<дата>/trades.parquet. Для таблиц без ленты используйте offline.")
        parent=source(ticker,options)
        if parent is None:
            if not missing_search or mode!="full":
                raise FileNotFoundError(f"{ticker} — запустите 01_robust_trial_selection.ipynb для {clock.mode()} или включите AUTO_BUILD_MARK7")
            from src.tradeflow.mark7_selection import build_selection
            print(ticker,"• нет отбора. Запускаю Mark 7 на его ленте.",flush=True)
            if missing_search["search"]["cost"]!=6:
                raise ValueError("Для Mark 8 используйте отбор при 6 б.п.")
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            parent=build_selection(ROOT,ticker,options["development_end"], **missing_search)
        if mode=="full" and not training_record(parent).is_file():
            raise FileNotFoundError(f"{ticker} — нет записи обучения в {parent}. Восстановите её или запустите 01 Mark 7.")
        info=published(ticker,options)
        if info[1].get("run_id") != parent.name:
            raise ValueError("Не совпадает номер запуска Mark 7 и папка результатов")
        if mode=="full":
            trained=load(training_record(parent))
            if trained.get("cost")!=6 or trained.get("ticker")!=ticker or trained["folds"]!=info[1]["folds"]:
                raise ValueError("Проверьте тикер, блоки и затраты в отборе Mark 7. Для Mark 8 требуется 6 б.п.")
            print("Параметры из Mark 7", {k:trained.get(k) for k in ("seed","clf_params","reg_params","cluster")})
        print(ticker,"• Mark 7",parent.name,"• до",info[1]["development_last_day"])
    c=prepare(mode,[ticker],options)
    if mode!="smoke" and (info[2].empty or not info[2].trial.nunique()):
        raise ValueError(f"{ticker} — нет полностью рассчитанных вариантов")
    rid=mode+"_"+datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
    c.update(run_id=rid,signature=signature(c))
    dest=HOME/"outputs"/rid
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"run.json",c)
    print(rid,ticker,flush=True)
    try:
        status=select(dest,c,ticker)
    except Exception as exc:
        save(dest/ticker/"error.json",{"kind":type(exc).__name__,"error":str(exc)})
        raise
    save(dest/"selection.json",{ticker:status})
    return dest


def parent_run(ticker, rid=None, *, end=None):
    """Выбрать завершённый отбор именно по инструменту и режиму выхода."""
    prefix="smoke_" if ticker=="SYN" else "full_"
    root=HOME/"outputs"
    if rid is not None and (not isinstance(rid,str) or not rid.startswith(prefix) or Path(rid).name!=rid):
        raise ValueError("Укажите имя папки RUN_ID или None")
    paths=[root/rid/"selection.json"] if rid else sorted(root.glob(prefix+"*/selection.json"),reverse=True)
    for p in paths:
        if not p.is_file() or load(p).get(ticker)!="ready":
            continue
        dest=p.parent
        c=load(dest/"run.json")
        if c["session_contract"]!=clock.contract() or (end and c["development_end"]!=end):
            continue
        if c["run_id"]!=dest.name or ticker not in c["tickers"]:
            raise ValueError(f"Нарушена связь запуска с тикером {dest}")
        loc=dest/ticker
        sp=load(loc/"fit/split.json")
        clock.require(sp,loc)
        if not (loc/"fit/plan.json").is_file() or sp.get("instrument",ticker)!=ticker:
            raise ValueError(f"Проверьте результаты 01 для {ticker}")
        print("Mark 8",dest.name,ticker,"• до",c["development_end"],clock.mode())
        return dest,c
    raise FileNotFoundError(f"Нет завершённого 01 Mark 8 для {ticker}, {clock.mode()}, {rid or 'автопоиск'}. Проверьте тикер, режим, дату и RUN_ID.")


def continue_notebook(ticker, stage, rid=None, *, overrides=None):
    from .mark8_compare import compare
    if stage not in ("time","state"):
        raise ValueError(stage)
    dest,c=parent_run(ticker,rid)
    folder = dest/ticker/stage
    changes=overrides or {}
    allowed={"bootstrap_draws","min_dependency_days","trace_stress","open_tolerance_sec",
             "state_theta_default","paired_search","search_budget","consensus_peer","rules"}
    if set(changes)-allowed:
        raise ValueError("Изменять параметры обучения можно только в 01")
    c.update(changes)
    if c["paired_search"] and not 8<=c["search_budget"]<=12:
        raise ValueError("Для парного поиска нужно от 8 до 12 попыток")
    if c["bootstrap_draws"]<=0 or c["open_tolerance_sec"]<0 or c["min_dependency_days"]<1:
        raise ValueError("Проверьте число повторов, допуск по времени и минимум дней")
    if (folder/"manifest.json").exists() and (folder/"comparison.csv").is_file():
        man=load(folder/"manifest.json")
        original=load(dest/"run.json")
        saved=man.get("stage_parameters",{})
        if "stage_parameters" not in man:
            original.setdefault("rules",dict(early=.75,late=1.25,slow=1.50,confirm_timeout=15,ttl=5,pause=60,margin=0.0))
        if man["symbol"]!=ticker or man["run_id"]!=dest.name or any(
            saved.get(k,original.get(k))!=c[k] for k in set(saved)|set(changes)):
            raise ValueError("В папке уже есть другой расчёт. Выполните новый 01 либо верните прежние параметры этапа.")
        print("Использую завершённый этап",folder)
    else:
        if folder.exists():
            # Сохраняем прерванные расчёты целиком вне целевой директории.
            folder.rename(folder.with_name(stage+"_partial_"+uuid4().hex[:8]))
        compare(ticker,c,dest/ticker,stage)
        m=load(folder/"manifest.json")
        save(folder/"manifest.json",m|dict(stage_parameters=changes))
    return dest
