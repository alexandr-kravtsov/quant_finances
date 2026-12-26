"""Проверка покрытия и диагностика старых Mark 8. Без обучения, отбора и отправки заявок."""
import argparse
from datetime import datetime, UTC
from pathlib import Path

import pandas as pd
import numpy as np

from src.tradeflow import session_clock as clock
from src.tradeflow import mark7_data as data
from .mark8_rank import HOME, ROOT, load, save


def local(t):
    return pd.Timestamp(int(t), unit="ns", tz=clock.ZONE).isoformat()


def coverage(raw):
    rows = []
    for day, (t, p, *_) in sorted(raw.items()):
        row = dict(day=day,ticks=len(t),first=local(t[0]) if len(t) else None,
                   last=local(t[-1]) if len(t) else None)
        for key in clock.MODES:
            try:
                e = clock.plan(day,t,p,key)
                row.update({key+"_tick":local(e.ts),key+"_price":e.price,key+"_index":e.index,
                            key+"_rule":e.rule,key+"_delay_s":(e.ts-e.at)/clock.NS})
            except clock.MissingClose as exc:
                row[key+"_rule"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows)


def diagnose(folder, symbol, trial, raw, out, *, use_saved_models=False):
    """Один диагностический счёт на B. В точке смены модели капитал и позиция сохраняются."""
    from .mark8_compare import stream_for
    from .mark8_forecast import score_bundle
    from .mark8_replay import sessions, reference, run, threshold
    from .mark8_policy import variants
    folder, out = Path(folder), Path(out)
    cfg = load(folder / "run.json")
    dest = folder / symbol / "fit"
    info = load(dest / "split.json")
    if (folder.name != cfg["run_id"] or symbol not in cfg["tickers"]
            or info["raw_sha256"] != data.raw_fingerprint(raw)):
        raise ValueError("Исходные данные отличаются. Нужна сохранённая лента этого запуска.")
    cfg = dict(cfg, gate_dir=None,exit_mode=clock.mode(),cutoff_msk=clock.setting())
    out.mkdir(parents=True,exist_ok=False)
    summary = []
    stream, folds, sources = [], {}, []
    plans = {"unchanged": {}, "confirm3": {}}
    for i, sp in enumerate(info["folds"]):
        days = sp["validation_b"]
        folder_i = dest / f"trial_{trial}/fold_{i}"
        m = load(folder_i / "manifest.json")
        identity = (symbol, trial, i, sp, cfg["run_id"], info["raw_sha256"])
        if identity != tuple(m[k] for k in ("instrument", "trial", "fold_id", "split", "run_id", "raw_sha256")):
            raise ValueError("Параметры расчёта и прогноза не совпадают")
        if (folder_i / "B.parquet").exists():
            part = stream_for(raw, days, folder_i, "B", m, cfg)
            source = "B.parquet"
        elif use_saved_models:
            pred = score_bundle(folder_i, raw, archive_diagnostic=True)
            pred = pred[pred.session_date.isin(days)].copy()
            if len(pred) != m["B"]["rows"]:
                raise ValueError("Количество восстановленных прогнозов изменилось")
            part = sessions(pred, raw, days, cfg)
            source = "model.pkl / прогнозы восстановлены, побитовое равенство не проверено"
        else:
            raise FileNotFoundError(f"{folder_i}/B.parquet. Если это ваши доверенные локальные "
                                    "модели, укажите --use-saved-models для повторного прогноза.")
        stream.extend(part)
        sources.append(source)
        policy, h = m["policy"], m["H_seconds"]
        for day in days:
            folds[day] = i
            plans["unchanged"][day] = reference(policy, h)
            plans["confirm3"][day] = variants(threshold(policy, cfg), h)["confirm3"]
    expected = [d for d in sorted(raw) if stream[0].day <= d <= stream[-1].day]
    if [s.day for s in stream] != expected:
        raise ValueError("Даты B должны быть последовательными и не повторяться. Проверьте разбиение.")
    for name, plan in plans.items():
        result = run(stream, cfg, {}, name, 6., cfg["lot_sizes"][symbol], policy_by_day=plan)
        for key in ("days", "fills", "episodes"):
            tab = getattr(result, key).copy()
            if "day" in tab:
                tab["fold"] = tab.day.map(folds)
            tab.to_csv(out / f"{name}_{key}.csv", index=False, encoding="utf-8-sig")
        if result.metrics["terminal_lots"] or result.days.unresolved.any():
            raise ArithmeticError("Незакрытая позиция")
        row = {k: (None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v)
               for k,v in result.metrics.items()}
        row.update(eligible_for_selection=False,diagnostic_only=True,exit_mode=clock.mode(),
                   policy=name,run_id=cfg["run_id"],trial=trial,symbol=symbol,cost_bps_rt=6,
                   raw_sha256=info["raw_sha256"],account="continuous_B_diagnostic")
        save(out / f"{name}_diagnostic.json", dict(row,sources=sources))
        summary.append(row)
        for i in range(len(info["folds"])):
            ss = [s for s in stream if folds[s.day] == i]
            rr = run(ss,cfg,{},name,6.,cfg["lot_sizes"][symbol],policy_by_day=plan)
            summary.append(dict(row, **rr.metrics) | dict(account=f"fold_{i}",eligible_for_selection=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--run-id", help="Без этого параметра проверяются только даты")
    parser.add_argument("--trial", type=int, default=53)
    parser.add_argument("--until", help="Последняя дата, ГГГГ-ММ-ДД. Только для проверки покрытия")
    parser.add_argument("--use-saved-models", action="store_true",
                        help="Разрешить чтение собственных доверенных model.pkl при отсутствии B.parquet")
    a = parser.parse_args()
    if not a.symbol.isalnum() or (a.run_id and (not a.run_id.startswith("full_") or
                                               Path(a.run_id).name != a.run_id or a.until)):
        parser.error("Неверный тикер, идентификатор или дата")
    folder = HOME / "outputs" / a.run_id if a.run_id else None
    until = load(folder / "run.json")["development_end"] if folder else a.until
    raw = data.load_raw(ROOT, a.symbol, last_day=until)
    out = HOME / "session_audit" / a.symbol / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    report = coverage(raw)
    report.to_csv(out / "coverage.csv", index=False, encoding="utf-8-sig")
    print(out, "дней в ленте", len(report))
    if folder:
        import os
        summary = []
        for key in clock.MODES:
            os.environ["JERICHON_EXIT_MODE"] = key
            summary.extend(diagnose(folder, a.symbol, a.trial, raw, out/key,
                                    use_saved_models=a.use_saved_models))
        pd.DataFrame(summary).to_csv(out/"comparison.csv",index=False,encoding="utf-8-sig")
        print(out/"comparison.csv")


if __name__ == "__main__":
    main()
