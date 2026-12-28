"""Настройки запуска исследований из VS Code и проверка входа Mark 6.4."""
import json
import os
from pathlib import Path

from . import session_clock as clock

ROOT = Path(__file__).resolve().parents[2]


def begin(ticker, exit_mode):
    """Каждый запуск явно выбирает тикер и время выхода из первой ячейки."""
    import re
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{0,15}", ticker):
        raise ValueError("Проверьте TICKER в первой ячейке")
    if exit_mode not in clock.MODES:
        raise ValueError("EXIT_MODE должен быть penultimate или at21")
    # Мост к существующему session_clock. Параметр ядра всегда заменяется значением ячейки.
    os.environ["JERICHON_EXIT_MODE"] = exit_mode
    print("Тикер", ticker, "• выход", clock.mode())
    return ticker


def folder6(root, ticker):
    """Только чтение. В публикации 26.12 пропущена папка с именем режима."""
    scoped = clock.out6(root, ticker)
    other = scoped.parent.parent / ticker
    if not (scoped / "manifest.json").is_file() and (other / "manifest.json").is_file():
        candidate = json.loads((other / "manifest.json").read_text(encoding="utf-8-sig"))
        if candidate.get("ticker") == ticker and candidate.get("session_contract") == clock.contract():
            return other
    return scoped


def strategy6(root, ticker):
    """Проверить идентичность настроек. При отсутствии экспорта достаточно локальных прогнозов."""
    out = folder6(root, ticker)
    mp = out / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"{ticker} — сначала выполните order_flow_mark_6.4.ipynb. Нет {mp}")
    m = json.loads(mp.read_text(encoding="utf-8-sig"))
    clock.require(m, mp)
    if m.get("ticker") != ticker or m.get("selected_trial") is None:
        raise ValueError(f"{ticker} — нет выбранной активной стратегии Mark 6.4")
    selected = next(x for x in m["scales"] if x["trial"] == m["selected_trial"])
    core = dict(ticker=ticker, run_id=m["run_id"], session_contract=clock.contract(),
                window_trades=selected["window"], horizon_seconds=selected["h"],
                policy=selected["mode"], policy_params=selected["params"],
                signal_scale=selected["scale"], max_entry_wait_seconds=m["max_entry_wait"],
                research_roundtrip_bps=6.0, mark="6.4", class_ids=[0, 1, 2],
                class_order=["down", "flat", "up"])
    for base in dict.fromkeys([out, clock.out6(root, ticker).parent.parent / ticker]):
        p = base / "export_compact" / m["run_id"] / f"{ticker}_strategy.json"
        if p.is_file():
            meta = json.loads(p.read_text(encoding="utf-8-sig"))
            clock.require(meta, p)
            # Первый формат экспорта содержал числовые метки без текстовых имён.
            if meta.get("class_ids")==[0,1,2]:
                meta.setdefault("class_order",["down","flat","up"])
            for k, expected in core.items():
                if meta.get(k) != expected:
                    raise ValueError(f"Расхождение {k} между {p} и {mp}")
            return meta, p
    if not (out / "local_forecasts.parquet").is_file():
        raise FileNotFoundError(f"Нет экспорта и прогнозов {ticker} для {m['run_id']}. "
                                "Выполните Mark 6.4 до последней ячейки в исходном окружении.")
    # Это только настройки для чтения воспроизводимых прогнозов, не экспорт весов.
    cfg=out/"checkpoints"/m["run_id"]/"config.json"
    step=json.loads(cfg.read_text(encoding="utf-8"))["step"] if cfg.exists() else 5
    return dict(core, metadata_only=True,decision_step_seconds=step,
                max_exit_wait_seconds=m["max_exit_wait"]), mp


def inspect_local(ticker, check_tape=False):
    """Проверка наличия входов без записи, загрузки моделей и запуска подбора."""
    from . import mark7_data
    from src.agents.tradeflow import mark8_rank
    c = dict(wf_runs={}, development_end="9999-12-31")
    tape = ROOT / "data/realtime" / ticker
    count = sum(1 for _ in tape.glob("*/trades.parquet"))
    print(f"\n{ticker}  |  {clock.mode()}  |  файлов ленты {count}")
    if not count:
        print("Для расчёта на рынке нужна исходная лента", tape / "<дата>" / "trades.parquet")
    out = folder6(ROOT, ticker)
    try:
        meta, _ = strategy6(ROOT, ticker)
        print("Mark 6.4", meta["run_id"], out)
        required = ["local_forecasts.parquet", "daily_equity.csv", "metrics.csv", "coverage.csv"]
        missing = [k for k in required if not (out / k).is_file()]
        ck = out / "checkpoints" / meta["run_id"]
        if not (ck / "config.json").is_file() or not (ck / "base.parquet").is_file():
            missing.append("checkpoints/" + meta["run_id"] + " (config.json, base.parquet)")
        if not list((ck / "raw").glob(f"{ticker}_*.npz")):
            missing.append("checkpoints/" + meta["run_id"] + "/raw")
        if missing:
            print("Восстановите файлы того же запуска для полной цепочки или повторите 6.4:", ", ".join(missing))
        else:
            print("Основные файлы 6.4 на месте. Для проверки запустите 02 и 03 Mark 7. Волатильность 3 доступна в baseline.")
        if not (out / "audit" / "test_fills.csv").exists():
            print("Для расчёта риска нужен JERICHON_mark_6_audit.ipynb.")
    except (OSError, ValueError, KeyError, StopIteration) as error:
        print("Проверьте результаты 6.4.", error)
    try:
        wf = mark8_rank.published(ticker, c)
        if wf is None:
            print("Для Mark 8 выполните 01_robust_trial_selection.ipynb с RUN_WALK_FORWARD=True.")
            return
        path, info, rows = wf
        conf = mark8_rank.load(mark8_rank.training_record(path))
        if conf["folds"] != info["folds"] or conf["ticker"] != ticker or rows.empty:
            raise ValueError(f"Проверьте блоки и тикер в {path}")
        print("Mark 7", path.name, "• блоков", len(info["folds"]), "• вариантов", rows.trial.nunique())
        if check_tape and count:
            raw = mark7_data.load_raw(ROOT, ticker, info["development_last_day"])
            if mark7_data.raw_fingerprint(raw) != info["development_raw_hash"]:
                print("Лента отличается. Восстановите исходные файлы или повторите 01 Mark 7 для этой истории.")
                return
            print("Состав и значения сделок совпали с Mark 7.")
        print("Далее 01_champion_selection.ipynb." if count else "В Mark 8 доступен только разбор опубликованных таблиц.")
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
        print("Проверьте вход Mark 8.", error)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Какие расчёты уже есть на диске")
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--check-tape", action="store_true", help="Сверить весь массив сделок с Mark 7")
    args = parser.parse_args()
    for name in args.tickers:
        if not name.isalnum():
            parser.error("Неверный тикер")
        inspect_local(name.upper(), args.check_tape)
