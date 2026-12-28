"""Локальный пересчёт. Запускайте из корня репозитория. Ордеров и сетевых запросов нет."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, UTC

from . import session_clock as clock

ROOT = Path(__file__).resolve().parents[2]
TF = ROOT / "research/tradeflow"
STAGES = ("frozen6", "mark6", "audit6", "selection7", "regimes7", "conditional7",
          "mark8", "vol2", "risk")


def cells(path, symbol, mode):
    """Выполнить ячейки доверенного локального ноутбука без записи его вывода."""
    ns = {"__name__":"__main__"}
    print(path, clock.mode(), flush=True)
    for i, cell in enumerate(json.loads(path.read_text(encoding="utf8"))["cells"],1):
        if cell["cell_type"] == "code":
            import re
            body = "".join(cell["source"])
            if "TICKER" not in ns:
                for key,value in [("TICKER",symbol), ("EXIT_MODE",mode)]:
                    body,n = re.subn(rf"(?m)^{key}\s*=.*$",f"{key}={value!r}",body,count=1)
                    if n!=1:
                        raise ValueError(f"Нет {key} в первой ячейке {path}")
            exec(compile(body,f"{path} / cell {i}","exec"),ns)
    return ns


def fast6(symbol, source, target):
    """Старая зафиксированная политика. Полный запрет на повторный подбор."""
    import pandas as pd
    import numpy as np
    from . import mark7_execution as ex, mark7_data as data

    meta = json.loads((source/"manifest.json").read_text(encoding="utf8"))
    if meta["ticker"] != symbol or meta["selected_trial"] is None:
        raise ValueError("Нет выбранной активной стратегии для данного тикера")
    cfg = next(row for row in meta["scales"] if row["trial"]==meta["selected_trial"])
    file = source/"local_forecasts.parquet"
    f = pd.read_parquet(file)
    if not f.ticker.eq(symbol).all() or not f.run_id.eq(meta["run_id"]).all():
        raise ValueError("Прогнозы и manifest.json не совпадают")
    f = f[f.window.eq(cfg["window"]) & f.h.eq(cfg["h"])].copy()
    if f.empty or f.ts.duplicated().any():
        raise ValueError("Нет прогнозов или повторяются решения")
    folder = source/"checkpoints"/meta["run_id"]/"raw"
    parts = []
    for day,g in f.groupby("day"):
        with np.load(folder/f"{symbol}_{day}.npz", allow_pickle=False) as a:
            t,p = a["t"],a["p"]
            ix = np.searchsorted(t,g.ts.to_numpy(dtype="datetime64[ns]").astype("int64"),"right")-1
            if (ix<0).any() or not np.array_equal(t[ix],g.ts.to_numpy(dtype="datetime64[ns]").astype("int64")):
                raise ValueError(f"Лента не совпадает — {day}")
            np.testing.assert_allclose(p[ix],g.price,rtol=1e-7)
            u = g.entry_ts.notna().to_numpy()
            j = ix[u]+1
            np.testing.assert_array_equal(t[j],g.entry_ts.to_numpy(dtype="datetime64[ns]").astype("int64")[u])
            np.testing.assert_allclose(p[j],g.entry_price.to_numpy()[u],rtol=1e-7)
            parts.append(clock.attach(g.copy(),t,p,day))
    f = pd.concat(parts,ignore_index=True)
    dest = target / clock.mode()
    dest.mkdir(parents=True,exist_ok=False)
    f[["day",*clock.COLUMNS]].drop_duplicates().to_csv(dest/"exits.csv",index=False)
    core = data.load_core(ROOT)
    rows = []
    cov = pd.read_csv(source/"coverage.csv")
    for period in ("train","validation_a","validation_b","test"):
        part = f[f.period.eq(period)]
        rec = cov[cov.period.eq(period)].iloc[0]
        days = sorted(path.stem[len(symbol)+1:] for path in folder.glob(f"{symbol}_*.npz")
                      if rec.start <= path.stem[len(symbol)+1:] <= rec.end)
        if len(part)!=rec.decision_events or len(days)!=rec.observed_days or not set(part.day)<=set(days):
            raise ValueError(f"Неполный период {period}")
        r,ff,ee,_ = ex.ledger(core,part,cfg["mode"],cfg["params"],cfg["scale"],6.,
                              meta["max_entry_wait"],days)
        ff.to_csv(dest/f"{period}_fills.csv",index=False)
        ee.to_csv(dest/f"{period}_episodes.csv",index=False)
        rows.append(dict(symbol=symbol,exit_mode=clock.mode(),trial=cfg["trial"],old_run=meta["run_id"],
                         period=period,selected_again=False,**{k:r[k] for k in (
                         "total_return","fees","fills","episodes","win_rate","drawdown")}))
    return rows


def run_one(stage,symbol,target,source):
    mode=clock.mode()
    if stage=="frozen6":
        import pandas as pd
        pd.DataFrame(fast6(symbol,source,target)).to_csv(target/clock.mode()/"metrics.csv",index=False)
    elif stage in ("mark6","audit6"):
        if stage=="mark6":
            ns=cells(TF/"mark_6/order_flow_mark_6.4.ipynb",symbol,mode)
            if ns.get("EXPORT_DIR") is None:
                print("Победил вариант без позиции. Активная модель не экспортирована.")
                return
        cells(TF/"mark_6/JERICHON_mark_6_audit.ipynb",symbol,mode)
    elif stage.endswith("7"):
        prefix={"selection7":"01","regimes7":"02","conditional7":"03"}[stage]
        cells(next((TF/"mark_7").glob(prefix+"_*.ipynb")),symbol,mode)
    elif stage=="mark8":
        for path in sorted((TF/"mark_8").glob("0[123]_*.ipynb")):
            cells(path,symbol,mode)
    elif stage=="vol2":
        from src.agents.volatility import data,study
        b=data.load_bundle(ROOT,symbol)
        for job in (study.economics,study.forecasting,study.filtering):
            job(b)
    elif stage=="risk":
        from src.agents.risk_manager.run import run
        run(mode="baseline",grid="standard")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",required=True,choices=STAGES)
    p.add_argument("--symbol",default="GAZP")
    p.add_argument("--mode",choices=(*clock.MODES,"both"),default="both")
    p.add_argument("--source",type=Path,help="Каталог прежнего расчёта Mark 6.4 для frozen6")
    p.add_argument("--child",type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if not a.symbol.isalnum() or Path.cwd().resolve()!=ROOT:
        p.error("Запускайте из корня проекта с корректным тикером")
    if a.child:
        run_one(a.stage,a.symbol,a.child,a.source or TF/"mark_6/outputs/mark_6_4"/a.symbol)
        return
    target = TF/"session_audit"/a.symbol/datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    keys=clock.MODES if a.mode=="both" else [a.mode]
    errors=[]
    for key in keys:
        env=dict(os.environ,JERICHON_EXIT_MODE=key,JERICHON_SYMBOL=a.symbol,MPLBACKEND="Agg")
        cmd=[sys.executable,"-m","src.tradeflow.recalculate",*sys.argv[1:],"--child",str(target)]
        if subprocess.run(cmd,env=env).returncode:
            errors.append(key)
    if errors:
        raise SystemExit("Расчёт не завершён — "+", ".join(errors))
    if a.stage=="frozen6":
        import pandas as pd
        d=pd.concat([pd.read_csv(target/k/"metrics.csv") for k in keys])
        d.to_csv(target/"comparison.csv",index=False,encoding="utf-8-sig")
        print(target/"comparison.csv")


if __name__=="__main__":
    main()
