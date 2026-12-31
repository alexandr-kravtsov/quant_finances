"""Входы Mark 2. Сохранённые прогнозы и явно выбранный повтор из полных лент."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.tradeflow import session_clock as clock
from src.agents.tradeflow import mark8_replay as m8

NS = 10**9
ZONE = "Europe/Moscow"


def check(ok, why):
    if not ok:
        raise ValueError(f"Mark 2: {why}")


def js(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет {path}. Нужны результаты именно выбранного запуска."
        )
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет {path}. Проверьте 01_champion_selection, 03_stateful_policy, 01_horizon_forecasts и 02_synergy_gate (JOINT=True). Подмены источника нет."
        )
    data = path.read_bytes()
    if sha256(data).hexdigest() == expected:
        return
    if path.suffix in (".json", ".csv"):
        # Git может сменить только переводы строк, например при checkout в Windows.
        lf = data.replace(b"\r\n", b"\n")
        if expected in {
            sha256(lf).hexdigest(),
            sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
        }:
            return
    raise ValueError(f"SHA256 не совпадает: {path}")


def purged(times, boundary):
    x = np.asarray(times)
    return (x > 0) & (x < boundary)


@dataclass
class Fold:
    index: int
    symbol: str
    run: str
    model: str
    policy: dict
    a: list
    b: list
    tape: dict
    scores: pd.DataFrame
    evidence: dict


def metadata(root, c):
    symbol = c["ticker"]
    tf = c["tf_id"]
    rid = c["vol_id"]
    for k in (tf, rid, symbol):
        check(k and Path(k).name == k and k not in (".", ".."), "неверный ID")
    run = root / "research/tradeflow/mark_8/outputs" / tf
    out = run / symbol
    vol = out / "volatility"
    models = root / "models/mark_8/volatility" / symbol / rid
    study = root / "research/volatility/mark_3/results" / rid
    reg = f"tape-v3|{c['exit_mode']}|Europe/Moscow|no_same_ts_entry"
    cfg = js(run / "run.json")
    check(
        (
            cfg["run_id"],
            cfg["mode"],
            cfg["exit_mode"],
            cfg["lot_sizes"][symbol],
            cfg["development_end"],
        )
        == (tf, "full", c["exit_mode"], c["lot"], c["end"]),
        "запуск, выход, лот или период",
    )
    check(js(run / "selection.json").get(symbol) == "ready", "отбор не завершён")
    plan = js(out / "fit/plan.json")
    check(
        plan["chosen"]
        and plan["chosen"][0]
        == c["trial"]
        == js(out / "selected_strategy.json")["champion"],
        "нет выбранной активной стратегии, риск не рассчитывается",
    )
    state = js(out / "state/manifest.json")
    split = js(out / "fit/split.json")
    doc = js(vol / "vol_input.json")
    training = js(study / "training.json")
    verify(vol / "vol_input.json", training["source_sha"])
    check(
        all(o["session_contract"] == reg for o in (state, split, doc, cfg, training)),
        "другой регламент выхода",
    )
    check(
        state["symbol"] == doc["instrument"] == training["ticker"] == symbol
        and state["run_id"] == training["tf_run_id"] == tf,
        "связь запусков",
    )
    check(
        state["raw_hash"] == doc["raw_sha256"] == split["raw_sha256"]
        and state["through"] == doc["development_end"] == c["end"],
        "история или граница",
    )
    check(
        len(doc["folds"]) == len(split["folds"])
        and c["folds"]
        and sorted(set(c["folds"])) == c["folds"],
        "список блоков",
    )
    previous = ""
    records = []
    for i, r in enumerate(doc["folds"]):
        sp = split["folds"][i]
        train, a, b = r["train"], r["A"], r["B"]
        check(
            train
            and a
            and b
            and train + a + b == sorted(set(train + a + b))
            and min(b) > previous
            and max(b) <= c["end"],
            "пересечение Train/A/B",
        )
        previous = max(b)
        check(
            sp == dict(train=train, validation_a=a, validation_b=b)
            and max(train) == r["trained_through"],
            "не тот период",
        )
        if i not in c["folds"]:
            continue
        name = f"fold_{i}"
        f = out / f"fit/trial_{c['trial']}" / name
        m = js(f / "manifest.json")
        vm = js(models / name / "manifest.json")
        check(
            (r["tf_run_id"], r["tf_trial"], r["fold_id"], r["lot"], r["H_seconds"])
            == (tf, c["trial"], i, c["lot"], c["horizon"]),
            "H, номер, лот или версия TF",
        )
        check(
            m["schema_version"] == vm["schema_version"] == 1
            and m["feature_version"] == "mark7_flow_ewma60"
            and m["session_contract"] == reg
            and m["run_id"] == tf
            and m["instrument"] == vm["instrument"] == symbol
            and m["trial"] == r["tf_trial"]
            and m["fold_id"] == i
            and m["split"] == sp
            and m["model_sha256"] == r["model_sha256"]
            and m["policy"] == r["policy"]
            and m["raw_sha256"] == doc["raw_sha256"]
            and m["training_through"] == max(train)
            and m["H_seconds"] == r["H_seconds"]
            and m["W_trades"] == r["W_trades"]
            and m["lot_size"] == r["lot"],
            "модель TF или временной блок",
        )
        check(
            vm["run_id"] == rid
            and vm["mode"] == "full"
            and vm["fold"] == r | {"development_end": c["end"]}
            and vm["train_through"] == max(train)
            and vm["threshold_through"] == max(a) < min(b),
            "идентификатор или календарь Volatility",
        )
        verify(f / "model.pkl", m["model_sha256"])
        records.append((i, r, m, vm, f))
    check(len(records) == len(c["folds"]), "нет указанного блока")
    return out, vol, study, models, doc, records


def load_tape(vol, doc, vm, days):
    tape = {}
    for day in days:
        path = vol / doc["tape"][day]
        with np.load(path, allow_pickle=False) as z:
            t, p = z["t"], z["p"]
        start = pd.Timestamp(day, tz=ZONE).value
        check(
            len(t) == len(p)
            and len(t) > 1
            and t.dtype == np.int64
            and start <= t[0] <= t[-1] < start + 86400 * NS
            and (np.diff(t) >= 0).all()
            and np.isfinite(p).all()
            and min(p) > 0,
            "неполная лента " + day,
        )
        check(
            sha256(t.tobytes() + p.tobytes()).hexdigest() == vm["raw_sha256"][day],
            "подмена ленты " + day,
        )
        tape[day] = (t, p)
    return tape


def validate_scores(z, r, tape, c):
    check(
        not z.empty
        and z.event_id.is_unique
        and z.decision_ts_ns.is_monotonic_increasing
        and z.decision_ts_ns.is_unique,
        "порядок/дубликаты решений",
    )
    for col in ["decision_ts_ns", "available_ts_ns"]:
        check(z[col].dtype == "int64", col)
    check(
        set(z.session_date) == set(r["A"] + r["B"])
        and z.available_ts_ns.le(z.decision_ts_ns).all(),
        "пустой день или недоступный прогноз",
    )
    for k, v in dict(
        instrument=c["ticker"],
        model_sha256=r["model_sha256"],
        fold_id=r["fold_id"],
        H_seconds=r["H_seconds"],
        W_trades=r["W_trades"],
        run_id=c["tf_id"],
        schema_version=1,
    ).items():
        check(z[k].eq(v).all(), k)
    p = z[["p_down", "p_flat", "p_up"]].to_numpy()
    check(
        np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(1), 1)
        and z.signal_scale.gt(0).all(),
        "вероятности",
    )
    for k in ("allow_long", "allow_short", "vol_ready", "ready"):
        check(z[k].dtype == bool, "ожидался bool " + k)
    for day, g in z.groupby("session_date"):
        t, p = tape[day]
        s = g.decision_ts_ns.to_numpy()
        j = t.searchsorted(s, "right") - 1
        check(
            (j >= 0).all()
            and (t[j] == s).all()
            and np.allclose(p[j], g.price_observed, rtol=1e-10),
            "цена на момент решения",
        )
        check(g.period.eq("A" if day in r["A"] else "B").all(), "перепутан период")
    return z


def _restore_base(root, c, doc, records):
    # Никакого выбора последнего каталога и подстановки альтернативных данных.
    import sklearn, catboost
    from src.tradeflow import mark7_data as data

    directory = root / c["raw_dir"]
    raw = {}
    for file in sorted(directory.glob(c["ticker"] + "_*.npz")):
        day = file.stem[-10:]
        if day <= c["end"]:
            with np.load(file, allow_pickle=False) as x:
                raw[day] = tuple(x[k] for k in "tpqs")
    check(
        data.raw_fingerprint(raw) == doc["raw_sha256"],
        f"нужен точный архив {directory}, включая прогрев",
    )
    for _, _, m, _, _ in records:
        for lib, version in [
            ("sklearn", sklearn.__version__),
            ("catboost", catboost.__version__),
            ("numpy", np.__version__),
            ("pandas", pd.__version__),
        ]:
            check(
                version == m["versions"][lib],
                f"{lib} {version}, для восстановления нужен {m['versions'][lib]}",
            )
    return raw, data.build_base(raw, c["ticker"], attach_exit=False)


def restore_scores(raw, base, tape, c, r, m, f):
    """Пересчёт по файлу модели пользователя. Новый опыт sigma, отдельный от замороженного фильтра."""
    from src.agents.tradeflow import mark8_forecast as tf
    from src.tradeflow import mark7_data as data
    from src.agents.volatility import mark3_forecast as vf
    from src.agents.volatility.mark3_gate import decide
    from catboost import CatBoostRegressor
    from threadpoolctl import threadpool_limits
    import sklearn

    check(sklearn.__version__ == m["versions"]["sklearn"], "версия sklearn")
    _, bundle = tf.read_bundle(f, archive_diagnostic=True)
    d = base.loc[base.day.isin(r["A"] + r["B"])].copy()
    h, w = r["H_seconds"], r["W_trades"]
    z = data.scale_data(d, raw, w, h)
    with threadpool_limits(limits=c["vol_fit"]["threads"]):
        X, names = data.feature_matrix(d, z, bundle["clusters"])
        check(names == m["feature_order"], "порядок признаков")
        probs, mu = data.predict_pair(bundle["pair"], X)
    g = tf.contract(tf.snapshots(d, raw, w, z), probs, mu, m, "replay")
    g["period"] = np.where(g.session_date.isin(r["A"]), "A", "B")
    for k in ("A", "B"):
        check((g.period == k).sum() == m[k]["rows"], "охват TF")
    opts = c["vol_fit"]
    hs = list(dict.fromkeys([h, *opts["extra_horizons"]]))
    parts = []
    labels = []
    idx = []
    valid = []
    start = int(pd.Timestamp(min(r["A"]), tz=ZONE).value)
    for day, frame in base[base.day.isin(tape)].groupby("day", sort=True):
        t, p = tape[day]
        times = frame.ts.to_numpy(dtype="datetime64[ns]").astype("int64")
        cutoff = clock.plan(day, t, p, c["exit_mode"]).at
        times = times[times < cutoff]
        x = vf.features(t, p, times, hs)
        if day in r["train"]:
            y = vf.labels(t, p, times, h).clock.to_numpy()
            _, ends = data.labels(t, p, times, h)
            mask = purged(ends, min(start, cutoff)) & np.isfinite(y)
            parts.append(x.loc[mask])
            labels.extend(y[mask])
        else:
            idx.extend(times)
            valid.append(x)
    a = pd.concat(parts, ignore_index=True)
    check(len(a) > 0, "нет разрешённых меток")
    model = CatBoostRegressor(
        iterations=opts["iterations"],
        depth=opts["depth"],
        learning_rate=opts["learning_rate"],
        random_seed=opts["seed"],
        thread_count=opts["threads"],
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(a, np.log(np.maximum(labels, 0.01)))
    # Только Train. Квантили не зависят от выбора на A или B.
    lo = float(np.quantile(np.exp(0.5 * model.predict(a)), opts["quantile"]))
    sig = np.exp(0.5 * model.predict(pd.concat(valid, ignore_index=True)))
    g = g.loc[g.decision_ts_ns.isin(idx)].copy().reset_index(drop=True)
    check(g.decision_ts_ns.tolist() == idx, "время прогноза разброса")
    g["sigma_clock_bps"] = sig
    g["vol_ready"] = np.isfinite(sig)
    g["model_id"] = "refit_clock_" + sha256(np.asarray(sig).tobytes()).hexdigest()[:16]
    g["cost_model_id"] = "rt6"
    gate = dict(mode="sigma", lo=lo, fallback="deny", version=g.model_id.iloc[0])
    allow = []
    for row in g.itertuples(index=False):
        x = row._asdict()
        allow.append(
            decide(
                x,
                x | {"ready": row.vol_ready},
                dict(action="OPEN_LONG", desired_side=1),
                gate,
            )["allow_new_risk"]
        )
    g["allow_long"] = g["allow_short"] = allow
    return g, dict(
        gate=gate,
        vol_train=len(a),
        scope="reconstructed TF + refitted Mark 3 clock, sigma gate on Train",
    )


def saved_scores(c, out, vol, study, models, rec):
    from src.agents.volatility.mark3_run import attach
    from src.agents.volatility.mark3_gate import decide
    from src.agents.tradeflow.mark8_volatility import decision_frame

    i, r, m, vm, f = rec
    rid = c["vol_id"]
    joint = vol / rid
    proof = js(joint / "integration.json")
    check(
        (proof["tf_run"], proof["vol_run"], proof["trial"])
        == (c["tf_id"], rid, c["trial"]),
        "не та связка запуска",
    )
    verify(out / "state/manifest.json", proof["state_sha256"])
    name = f"fold_{i}"
    d = js(models / "decision.json")
    check(d["mode"] == "full" and d["run_id"] == rid, "версия фильтра")
    hashes = {k.replace(chr(92), "/"): v for k, v in d["hashes"].items()}
    for file in ("thresholds.json", "manifest.json"):
        verify(models / name / file, hashes[name + "/" + file])
    threshold = js(models / name / "thresholds.json")
    check(
        threshold["common"]["lot"] == c["lot"]
        and threshold["common"]["version"] == rid + "-" + str(i),
        "версия порогов",
    )
    verify(vol / r["forecast"], r["forecast_sha256"])
    scores = study / name / "scores.parquet"
    verify(scores, vm["scores_sha256"])
    tab = pd.read_parquet(scores)
    check(
        tab.model_id.eq(vm["model_sha256"]).all() and tab.cost_model_id.eq("rt6").all(),
        "несовместимые прогнозы",
    )
    g = attach(tab, threshold["challenger"]["forecast"])
    gatepath = (
        joint / "gates" / c["ticker"] / f"trial_{c['trial']}" / name / "B.parquet"
    )
    verify(gatepath, proof["gate_sha256"][name])
    # Для A применяем одну уже замороженную на A версию. A остаётся исследовательским.
    for role in ("A", "B"):
        mask = g.period.eq(role)
        gate = decision_frame(
            tab.loc[mask].assign(period="B"), threshold, attach, decide
        ).reset_index(drop=True)
        if role == "B":
            pd.testing.assert_frame_equal(
                gate,
                pd.read_parquet(gatepath).reset_index(drop=True),
                check_dtype=False,
            )
        for k in ("allow_long", "allow_short"):
            g.loc[mask, k] = gate[k].to_numpy()
    for k in ("allow_long", "allow_short"):
        g[k] = g[k].astype(bool)
    tf = pd.read_parquet(vol / r["forecast"])
    tf = tf[tf.session_date.isin(r["A"] + r["B"])]
    fields = "event_id decision_ts_ns available_ts_ns price_observed p_down p_flat p_up mu_bps signal_scale ready".split()
    pd.testing.assert_frame_equal(
        g[fields].reset_index(drop=True),
        tf[fields].reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    return g, dict(
        gate=threshold["challenger"],
        scope="saved Mark 8 + Mark 3, thresholds fitted on A",
    )


def market(root, c):
    out, vol, study, models, doc, records = metadata(root, c)
    if c["source"] == "restore":
        raw, base = _restore_base(root, c, doc, records)
    else:
        check(c["source"] == "saved", "источник")
    blocks = []
    for rec in records:
        i, r, m, vm, f = rec
        tape = load_tape(vol, doc, vm, r["train"] + r["A"] + r["B"])
        if c["source"] == "restore":
            g, info = restore_scores(raw, base, tape, c, r, m, f)
        else:
            g, info = saved_scores(c, out, vol, study, models, rec)
        g = validate_scores(g, r, tape, c)
        info.update(
            raw=doc["raw_sha256"],
            trained_through=r["trained_through"],
            B_selected=True,
            vol_id=g.model_id.iloc[0],
        )
        blocks.append(
            Fold(
                i,
                c["ticker"],
                c["tf_id"],
                r["model_sha256"],
                m8.reference(r["policy"], r["H_seconds"]),
                r["A"],
                r["B"],
                {d: tape[d] for d in r["A"] + r["B"]},
                g,
                info,
            )
        )
    return blocks


def synthetic(c):
    rng = np.random.default_rng(c["seed"])
    opt = c["toy"]
    n = opt["observations"]
    check(
        n >= 8 and min(opt["train"], opt["a"], opt["b"]) > 0, "слишком короткая лента"
    )
    blocks = []
    days = iter(
        pd.bdate_range(
            opt["start"],
            periods=sum([opt["train"], opt["a"], opt["b"]]) * len(c["folds"]),
        ).strftime("%Y-%m-%d")
    )
    for i in c["folds"]:
        train = [next(days) for _ in range(opt["train"])]
        a = [next(days) for _ in range(opt["a"])]
        b = [next(days) for _ in range(opt["b"])]
        stream = {}
        rows = []
        for day in train + a + b:
            ts = pd.Timestamp(day + " " + opt["open"], tz=ZONE).value
            t = ts + np.arange(2 * n + 2, dtype=np.int64) * NS
            sign = np.sin(np.arange(n) * 0.21 + rng.normal()) + 0.35 * rng.normal(
                size=n
            )
            sig = 8 + 28 * rng.random(n)
            mu = sign * opt["signal_bps"]
            # Только прошедшие признаки. Следующее изменение содержит независимый шум.
            p = opt["price"] * np.exp(
                np.cumsum(np.repeat(mu, 2).tolist() + [0.0, 0.0]) * opt["drift"] * 1e-4
                + np.cumsum(rng.normal(0, opt["noise_bps"], len(t))) * 1e-4
            )
            if day in train:
                continue
            stream[day] = t, p
            for j in range(n):
                u = 0.36 * np.tanh(sign[j])
                now = int(t[2 * j])
                rows.append(
                    dict(
                        session_date=day,
                        event_id=f"{c['ticker']}:{now}:0",
                        instrument=c["ticker"],
                        decision_ts_ns=now,
                        available_ts_ns=now,
                        price_observed=float(p[2 * j]),
                        p_up=0.4 + u,
                        p_down=0.4 - u,
                        p_flat=0.2,
                        mu_bps=float(mu[j]),
                        signal_scale=opt["scale"],
                        ready=True,
                        seq=0,
                        period="A" if day in a else "B",
                        H_seconds=c["horizon"],
                        W_trades=opt["window"],
                        vol_ready=j > 0,
                        sigma_clock_bps=float(sig[j]),
                        allow_long=bool(sig[j] >= opt["gate_bps"]),
                        allow_short=bool(sig[j] >= opt["gate_bps"]),
                        model_id="toy-vol",
                        regime_id=0,
                        trade_rate=1.0,
                        ready_w=True,
                        gap_bps=0.0,
                        spread_proxy_bps=np.nan,
                        history_trades=2 * j + 1,
                    )
                )
        blocks.append(
            Fold(
                i,
                c["ticker"],
                "toy",
                "toy-tf",
                m8.reference(opt["policy"], c["horizon"]),
                a,
                b,
                stream,
                pd.DataFrame(rows),
                dict(
                    scope="Синтетика, без обучения",
                    trained_through=max(train),
                    B_selected=False,
                    vol_id="toy-vol",
                ),
            )
        )
    return blocks


def load_blocks(root, c):
    blocks = synthetic(c) if c["source"] == "synthetic" else market(Path(root), c)
    for f in blocks:
        check(
            f.evidence["trained_through"] < min(f.a) <= max(f.a) < min(f.b),
            "периоды пересеклись",
        )
        check(
            f.policy["h"] == c["horizon"] and f.symbol == c["ticker"],
            "горизонт или инструмент",
        )
    return blocks


def audit_archives(root):
    """Доступные CSV показывают действия, но не полный ряд исходных намерений."""
    records = []
    for f in sorted(
        (Path(root) / "research/tradeflow/mark_8/outputs").glob("*/*/state/actions.csv")
    ):
        x = pd.read_csv(f)
        x = x[x.cost.eq(6)]
        for (trial, policy), g in x.groupby(["trial", "variant"]):

            def count(actions):
                return int(g.loc[g.action.isin(actions), "count"].sum())

            records.append(
                dict(
                    run=f.parents[2].name,
                    ticker=f.parents[1].name,
                    trial=trial,
                    policy=policy,
                    total=int(g["count"].sum()),
                    hold=count(["HOLD", "FLAT"]),
                    adjust=count(["REDUCE", "INCREASE"]),
                    open=count(["OPEN_LONG", "OPEN_SHORT"]),
                    reverse=count(["REVERSE"]),
                    close=count(["CLOSE"]),
                )
            )
    return pd.DataFrame(records)
