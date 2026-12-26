"""Общий регламент закрытия для исследований. Время ленты в наносекундах UTC."""
import os
from typing import NamedTuple
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ZONE = "Europe/Moscow"
NS = 1_000_000_000
WAIT = 5 * NS
COLUMNS = ["eod_at", "eod_ts", "eod_price", "eod_rule", "eod_index", "eod_contract"]


class MissingClose(ValueError):
    """Нет наблюдаемой цены для обязательного выхода."""


MODES = ("penultimate", "at21")


def mode():
    key = os.environ.get("JERICHON_EXIT_MODE", "penultimate")
    if key not in (*MODES, "observed23"):
        raise ValueError("JERICHON_EXIT_MODE = penultimate или at21")
    return key


def setting():
    return {"penultimate": "penultimate", "at21": "21:00", "observed23": "23:00"}[mode()]


def contract():
    return "tape-v3|" + mode() + "|Europe/Moscow|no_same_ts_entry"


def scope(parent):
    return Path(parent) / mode()


def out6(root, symbol):
    return scope(Path(root)/"research/tradeflow/mark_6/outputs/mark_6_4") / symbol


def model6(root, symbol):
    import json
    folder = out6(root, symbol)
    m = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    require(m, folder)
    if m["ticker"] != symbol or m["selected_trial"] is None:
        raise ValueError(f"{symbol} — нет выбранной активной стратегии")
    path = folder/"export_compact"/m["run_id"]/f"{symbol}_strategy.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    require(meta, path)
    if meta["run_id"] != m["run_id"] or meta["ticker"] != symbol:
        raise ValueError("Пакет и расчёт не совпадают")
    return path


def require(meta, source):
    if meta.get("session_contract") != contract():
        raise MissingClose(f"{source} — старый расчёт или другое время выхода. Нужен {contract()}")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cutoff_ns(day, time=None):
    date = pd.Timestamp(str(day)).date()
    return int(pd.Timestamp(f"{date} {time or "23:00"}", tz=ZONE).value)


def resolve(t, p, cutoff):
    """Индекс первого тика в [T,T+5с]. При отсутствии такого тика возвращаем -1."""
    t, p = np.asarray(t), np.asarray(p)
    if len(t) != len(p) or (len(t) and (t.dtype.kind not in "iu" or np.any(t[1:] < t[:-1]))):
        raise ValueError("Нарушена хронология или размерность ленты")
    i = int(np.searchsorted(t, cutoff, side="left"))
    if i == len(t) or int(t[i]) - cutoff > WAIT:
        return -1
    if not np.isfinite(p[i]) or p[i] <= 0:
        raise ValueError("Неверная цена выхода")
    return i


class Exit(NamedTuple):
    at: int
    ts: int
    price: float
    index: int
    rule: str


def plan(day, t, p, key=None):
    """Нормализованная лента по времени и TRADENO. Индекс считается по строкам."""
    key = key or mode()
    t, p = np.asarray(t), np.asarray(p)
    if len(t) != len(p) or t.dtype.kind not in "iu" or np.any(t[1:] < t[:-1]):
        raise ValueError("Неверная хронология или размерность ленты")
    if not len(t):
        raise MissingClose(f"{day} — нет ленты")
    start = cutoff_ns(day,"00:00")
    if int(t[0]) < start or int(t[-1]) >= start + 86400*NS:
        raise ValueError(f"{day} — проверьте фактическую дату МСК")
    at = cutoff_ns(day,"21:00")
    if key == "observed23":
        at = cutoff_ns(day,"23:00")
        i = resolve(t,p,at)
        if i < 0:
            raise MissingClose(f"{day} — нет цены в интервале от 23:00 до 23:00:05")
        rule = key
    elif key == "at21" and int(t[-1]) >= at:
        i = int(np.searchsorted(t,at,"left"))
        rule = "at21"
    elif key in MODES:
        if len(t) < 2:
            raise MissingClose(f"{day} — нет предпоследней сделки")
        i = len(t)-2
        at = int(t[i])
        rule = "penultimate" if key == "penultimate" else "fallback"
    else:
        raise ValueError(key)
    if not np.isfinite(p[i]) or p[i] <= 0:
        raise ValueError(f"{day} — неверная цена выхода")
    return Exit(at,int(t[i]),float(p[i]),i,rule)


def attach(df,t,p,day=None):
    if day is None:
        if not len(t):
            raise MissingClose("Нет ленты")
        day = pd.Timestamp(int(t[0]),unit="ns",tz=ZONE).date()
    e = plan(day,t,p)
    df["eod_at"] = pd.Timestamp(e.at,unit="ns",tz="UTC")
    df["eod_ts"] = pd.Timestamp(e.ts,unit="ns",tz="UTC")
    df["eod_price"] = e.price
    df["eod_rule"] = e.rule
    df["eod_index"] = e.index
    df["eod_contract"] = contract()
    return df


def preflight(raw,days):
    missing = []
    for day in sorted(set(days)):
        if day not in raw:
            missing.append(day)
            continue
        try:
            plan(day,*raw[day][:2])
        except MissingClose:
            missing.append(day)
    if missing:
        fail(missing)


def fail(missing):
    raise MissingClose(f"Не подтверждён выход ({mode()}) для {len(missing)} сессий — "
                       + ", ".join(map(str,missing)) + ". Проверьте ленту и режим расчёта.")


def executable(frame,max_wait=5.0):
    """Фильтруем момент решения и исполнения. Исключаем всю группу времени выхода."""
    if not set(COLUMNS) <= set(frame):
        raise MissingClose("Старые прогнозы. Пересоберите события из исходной ленты.")
    if frame.empty:
        return frame.copy()
    if frame.day.isna().any() or frame[COLUMNS].isna().any().any():
        raise ValueError("Не задана дата или параметры выхода")
    table = frame[["day", *COLUMNS]].drop_duplicates()
    if table.day.duplicated().any():
        raise ValueError("Для одной даты получены разные данные выхода")
    for e in table.itertuples():
        at, ts = e.eod_at.value, e.eod_ts.value
        start = cutoff_ns(e.day,"00:00")
        ok = (e.eod_contract == contract() and start <= at <= ts < start+86400*NS
              and np.isfinite(e.eod_price) and e.eod_price>0 and e.eod_index>=0)
        if mode()=="at21":
            gate = cutoff_ns(e.day,"21:00")
            ok &= ((e.eod_rule=="at21" and at==gate) or
                   (e.eod_rule=="fallback" and at==ts<gate))
        elif mode()=="penultimate":
            ok &= e.eod_rule=="penultimate" and at==ts
        else:
            ok &= e.eod_rule=="observed23" and at==cutoff_ns(e.day) and ts-at<=WAIT
        if not ok:
            fail([e.day])
    at = frame.eod_at
    wait = (frame.entry_ts - frame.ts).dt.total_seconds()
    valid = (wait.gt(0) & wait.le(max_wait) & frame.ts.lt(at) & frame.entry_ts.lt(at)
             & np.isfinite(frame.entry_price) & frame.entry_price.gt(0))
    q = frame.loc[valid].copy()
    q["session_end"] = q.eod_ts
    q["last_price"] = q.eod_price
    return (q.sort_values(["day", "entry_ts", "ts"], kind="stable")
            .drop_duplicates(["day", "entry_ts"], keep="last").reset_index(drop=True))
