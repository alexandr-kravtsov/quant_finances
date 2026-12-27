import argparse, json, uuid, hashlib, joblib, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .mark3_forecast import features, labels, fit, metrics, N
from .mark3_replay import prepare, run, score

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "research/volatility/mark_3"


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf8")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def synthetic():
    rng = np.random.default_rng(42)
    tape = {}
    rows = []
    for i in range(9):
        day = f"2025-01-{i + 1:02d}"
        start = " 20:20" if clock.mode() == "at21" else " 22:20"
        t = pd.Timestamp(day + start, tz="Europe/Moscow").value + np.arange(2402, dtype=np.int64) * N
        p = 100 * np.exp(np.cumsum(rng.normal(0, 0.00022, len(t))))
        tape[day] = (t, p)
        for j in range(0, 2400, 5):
            s = np.sin(j / 29)
            rows.append(
                dict(
                    session_date=day,
                    event_id=f"TOY:{t[j]}:0",
                    decision_ts_ns=t[j],
                    price_observed=p[j],
                    p_down=0.4 - 0.3 * s,
                    p_flat=0.2,
                    p_up=0.4 + 0.3 * s,
                    mu_bps=20 * s,
                    signal_scale=0.25,
                    ready=True,
                )
            )
    days = list(tape)
    return (
        "TOY",
        tape,
        [
            (
                dict(
                    fold_id="0",
                    H_seconds=595,
                    W_trades=1245,
                    lot=10,
                    train=days[:5],
                    A=days[5:7],
                    B=days[7:],
                    policy=dict(mode="reverse", params=dict(threshold=1.0)),
                ),
                pd.DataFrame(rows),
            )
        ],
    )


from src.tradeflow import session_clock as clock
def inputs(mode, opt):
    if mode == "smoke":
        return synthetic()
    if mode == "baseline":
        from .data import load_bundle, raw_day

        b = load_bundle(ROOT, opt["ticker"])
        f = b["forecasts"]
        c = b["cfg"]
        z = f[f.period != "test"].copy()
        z["session_date"] = z.day
        z["decision_ts_ns"] = z.ts.astype("datetime64[ns, UTC]").astype("int64")
        z["price_observed"] = z.price
        z["signal_scale"] = c["scale"]
        z["ready"] = True
        z["event_id"] = b["ticker"] + ":" + z.decision_ts_ns.astype(str) + ":0"
        return (
            b["ticker"],
            {d: raw_day(b, d)[:2] for d in z.day.unique()},
            [
                (
                    dict(
                        fold_id="legacy",
                        H_seconds=c["h"],
                        W_trades=c["window"],
                        lot=opt["legacy_lot"],
                        train=b["dates"]["train"],
                        A=b["dates"]["validation_a"],
                        B=b["dates"]["validation_b"],
                        policy=dict(mode=c["mode"], params=c["params"]),
                    ),
                    z,
                )
            ],
        )
    path = Path(opt["input"])
    if not path.is_absolute(): path = ROOT / path
    doc = read(path)
    clock.require(doc,path)
    root = path.parent
    ticker = doc["instrument"]
    tape = {}
    folds = []
    for day, file in doc["tape"].items():
        with np.load(root / file, allow_pickle=False) as a:
            tape[day] = (a["t"], a["p"])
    for c in doc["folds"]:
        require(max(c["B"]) <= doc["development_end"], "development boundary")
        f = root / c["forecast"]
        z = pd.read_parquet(f)
        require(sha(f) == c["forecast_sha256"], "forecast hash")
        for k, v in dict(
            instrument=ticker,
            H_seconds=c["H_seconds"],
            W_trades=c["W_trades"],
            fold_id=c["fold_id"],
            model_sha256=c["model_sha256"],
            schema_version=1,
            cost_model_id="rt6",
        ).items():
            require(z[k].eq(v).all(), k)
        require((z.available_ts_ns <= z.decision_ts_ns).all(), "late TF")
        require((z.exchange_ts_ns <= z.decision_ts_ns).all(), "future tick")
        require(c["trained_through"] < min(c["A"]), "TF fit dates")
        c["development_end"] = doc["development_end"]
        folds.append((c, z))
    require(len(folds) > 0, "no folds")
    return ticker, tape, folds


keys = "event_id session_date decision_ts_ns price_observed p_down p_flat p_up mu_bps signal_scale ready".split()


def forecast(mode, ticker, tape, c, z, opt, out, model):
    h = int(c["H_seconds"])
    hs = list(dict.fromkeys([h, 60, 140, 1200]))
    require(max(c["train"]) < min(c["A"]) <= max(c["A"]) < min(c["B"]), "fold order")
    period = {d: k for k in ["train", "A", "B"] for d in c[k]}
    require(
        set(z.session_date) <= set(period)
        and z.event_id.is_unique
        and z.event_id.notna().all(),
        "IDs/calendar",
    )
    require(
        z.decision_ts_ns.dtype == "int64" and z.decision_ts_ns.is_unique,
        "complete timestamps",
    )
    require(z.ready.dtype == bool, "ready bool")
    u = z[z.ready]
    probs = u[["p_down", "p_flat", "p_up"]]
    require(
        (probs >= 0).all().all()
        and np.allclose(probs.sum(axis=1), 1)
        and (u.signal_scale > 0).all()
        and np.isfinite(u.mu_bps).all(),
        "TF values",
    )
    z = z.sort_values("decision_ts_ns").reset_index(drop=True)
    split = z.session_date.map(period).values
    X = []
    Y = []
    hashes = {}
    for day, g in z.groupby("session_date"):
        t, p = tape[day]
        d = g.decision_ts_ns.values
        begin = pd.Timestamp(day, tz="Europe/Moscow").value
        require(
            len(t) > 0 and t.dtype == np.int64
            and np.all(np.diff(t) >= 0)
            and begin <= t[0] <= t[-1] < begin + 86400 * N
            and np.isfinite(p).all()
            and min(p) > 0
            and len(t) == len(p),
            f"Лента {day} — проверьте дату МСК, порядок, цены и тип времени {t.dtype} (нужен int64 в нс)",
        )
        ix = t.searchsorted(d, "right") - 1
        require(
            np.all(ix >= 0)
            and np.all(t[ix] == d)
            and np.allclose(g.price_observed, p[ix], rtol=1e-8),
            "snapshot " + day,
        )
        require(
            len(np.unique(d // (5 * N))) == len(d)
            and np.all(t[t.searchsorted(d // (5 * N) * (5 * N))] == d),
            "bucket",
        )
        X.append(features(t, p, d, hs))
        Y.append(labels(t, p, d, h))
        hashes[day] = hashlib.sha256(t.tobytes() + p.tobytes()).hexdigest()
    X = pd.concat(X, ignore_index=True)
    Y = pd.concat(Y, ignore_index=True)
    preds, models, weights = fit(X, Y, split, h, opt | dict(horizons=hs))
    for name, tab in zip(["forecast_metrics", "calibration"], metrics(Y, preds, split)):
        tab.to_csv(out / (name + ".csv"), index=False)
    ev = pd.read_csv(out / "forecast_metrics.csv")
    ev = ev[(ev.period == "A") & (ev.target == "event")].dropna(
        subset=["qlike_0.01", "spearman"]
    )
    event_choice = "multi"
    if len(ev):
        ev = ev[ev.n >= 0.95 * ev.n.max()]
        event_choice = ev.loc[
            (
                ev["qlike_0.01"].rank()
                + ev.log_mae.rank()
                + ev.spearman.rank(ascending=False)
            ).idxmin(),
            "model",
        ]
    m = model / "train.joblib"
    joblib.dump(models, m, compress=3)
    digest = sha(m)
    z = z[
        keys
        + [
            k
            for k in [
                "regime_id",
                "exchange_ts_ns",
                "received_ts_ns",
                "source",
                "run_id",
                "feature_version",
                "model_sha256",
            ]
            if k in z
        ]
    ].copy()
    z["instrument"] = ticker
    z["event_choice"] = event_choice
    z["fold_id"] = c["fold_id"]
    z["H_seconds"] = h
    z["W_trades"] = c["W_trades"]
    z["cost_model_id"] = "rt6"
    z["period"] = split
    z["schema_version"] = 1
    z["available_ts_ns"] = z.decision_ts_ns
    z["model_id"] = digest
    for (k, name), v in preds.items():
        z[k + "_" + name if k in ("clock", "event") else k] = v
    z = z[z.period != "train"].copy()
    z.to_parquet(out / "scores.parquet", index=False)
    save(
        model / "manifest.json",
        dict(
            schema_version=1,
            mode=mode,
            run_id=out.parent.name,
            instrument=ticker,
            fold=c,
            feature_order=list(X),
            horizons=hs,
            weights=weights,
            event_choice=event_choice,
            train_through=max(c["train"]),
            threshold_through=max(c["A"]),
            development_end=c.get("development_end", max(c["B"])),
            model_sha256=digest,
            raw_sha256=hashes,
            coverage={k: int((split == k).sum()) for k in ["train", "A", "B"]},
            missing_days=sorted(set(period) - set(z.session_date) - set(c["train"])),
            scores_sha256=sha(out / "scores.parquet"),
            params=opt,
            live_approved=False,
        ),
    )
    return z


def attach(z, model):
    a = z.copy()
    for k in ["clock", "event"]:
        a["sigma_" + k + "_bps"] = np.sqrt(
            a[k + "_" + (model if k == "clock" else z.event_choice.iloc[0])].clip(
                lower=0
            )
        )
    a["vol_ready"] = np.isfinite(
        a[
            [
                "sigma_clock_bps",
                "sigma_event_bps",
                "p_long",
                "p_short",
                "p_move_gt_cost",
                "efficiency_pred",
            ]
        ]
    ).all(axis=1)
    return a


def gates(z, tape, c, opt, out, model):
    common = dict(
        capital=opt["capital"],
        lot=c["lot"],
        weak=opt["weak"],
        strong=opt["strong"],
        fallback=opt["fallback"],
        available_days=list(z.session_date.unique()),
        version=out.parent.name + "-" + str(c["fold_id"]),
    )

    def ctx(name, part):
        return prepare(
            attach(z[z.period == part], name), tape, sorted(c[part]), c["policy"] | {"H_seconds":c["H_seconds"]}
        )

    base = common | dict(mode="none")
    ref = run(ctx("multi", "A"), base, 6, detail=True)
    n = ref[0]["episodes"]
    candidates = []
    for name in ["H", "multi", "HAR", "EWMA", "equal", "blend"]:
        a = ctx(name, "A")
        cohort = run(a, base, 6, detail=True)[-1]
        for kind in ["sigma", "joint"] + (
            ["confidence", "band", "move", "side", "er"] if name == "multi" else []
        ):
            v = [score(kind, r, r, s) for r, s in cohort if r["vol_ready"]]
            if not v:
                continue
            for q in opt["quantiles"]:
                cfg = dict(
                    mode=kind,
                    lo=float(np.quantile(v, q / 2 if kind == "band" else q)),
                    forecast=name,
                )
                if kind == "band":
                    cfg["hi"] = float(np.quantile(v, 1 - q / 2))
                m = run(a, common | cfg, 6)[0]
                candidates.append(dict(**cfg, **m, retention=m["episodes"] / max(n, 1)))
    A = pd.DataFrame(candidates)
    A.to_csv(out / "search_A.csv", index=False)
    chosen = {}
    if n and len(A):
        for kind, g in A.groupby("mode"):
            for r in opt["targets"]:
                b = (
                    g.assign(gap=(g.retention - r).abs())
                    .sort_values(
                        ["gap", "net", "drawdown"], ascending=[True, False, False]
                    )
                    .iloc[0]
                )
                cfg = dict(
                    mode=kind,
                    forecast=b.forecast,
                    lo=float(b.lo),
                    goal=r,
                    A_retention=float(b.retention),
                    A_net=float(b.net),
                )
                if kind == "band":
                    cfg["hi"] = float(b.hi)
                chosen[kind + str(round(r * 100))] = cfg
    eligible = [
        x
        for x in chosen.values()
        if x["goal"] >= 0.7
        and x["A_retention"] >= 0.7
        and x["A_retention"] * n >= opt["min_episodes"]
    ]
    best = max(
        eligible or [x for x in chosen.values() if x["goal"] >= 0.7],
        key=lambda x: x["A_net"],
        default=dict(mode="none", forecast="multi"),
    )
    save(
        model / "thresholds.json",
        dict(
            common=common,
            challenger=best,
            candidates=chosen,
            mode="development",
            reverse="close",
        ),
    )
    f = attach(z, best["forecast"])
    cols = "event_id instrument session_date decision_ts_ns available_ts_ns fold_id H_seconds cost_model_id schema_version model_id sigma_clock_bps sigma_event_bps p_move_gt_cost p_long p_short efficiency_pred vol_ready".split()
    f = f[cols].rename(columns={"vol_ready": "ready"})
    f["run_id"] = out.parent.name
    f["source"] = "volatility"
    f["feature_version"] = "M3.1"
    f["model_sha256"] = f.model_id
    f.to_parquet(out / "forecasts_oof.parquet", index=False)
    variants = {
        "B": dict(mode="none", forecast="multi"),
        "C": best,
        "D": dict(mode="none", forecast="multi"),
        "E": best,
        "reverse_only_hold": best | dict(scope="reverse_only", reverse="hold"),
        "reverse_only_close": best | dict(scope="reverse_only", reverse="close"),
        **chosen,
    }
    results = []
    logs = [[], [], [], []]
    for cost in [6, 8, 12]:
        for name in dict.fromkeys(v["forecast"] for v in variants.values()):
            b = ctx(name, "B")
            for vid, cfg in variants.items():
                if cfg["forecast"] != name:
                    continue
                full = vid in (
                    "B",
                    "C",
                    "D",
                    "E",
                    "reverse_only_hold",
                    "reverse_only_close",
                )
                m, e, l, d, t, _ = run(b, common | cfg, cost, vid in ("D", "E"), full)
                tag = dict(variant=vid, cost=cost, fold_id=c["fold_id"])
                if vid == "B":
                    baseline = m
                    old = e
                    daily = d
                match = {x["event_id"] for x in e}
                for sign, k in [(1, "winners"), (-1, "losers")]:
                    ids = {x["event_id"] for x in old if x["net"] * sign > 0}
                    m[k + "_retained"] = len(match & ids)
                    m[k + "_base"] = len(ids)
                for k in ("episodes", "fills", "turnover"):
                    m[k + "_retention"] = m[k] / baseline[k] if baseline[k] else np.nan
                for x, y in zip(d, daily):
                    x["delta"] = x["net"] - y["net"]
                if len(d) >= 3:
                    ix = np.random.default_rng(53).integers(
                        0, len(d) - 2, (500, (len(d) + 2) // 3)
                    )
                    ix = (ix[:, :, None] + np.arange(3)).reshape(500, -1)[:, : len(d)]
                    m["delta_low"], m["delta_high"] = np.quantile(
                        np.array([x["delta"] for x in d])[ix].sum(1), [0.025, 0.975]
                    )
                results.append(tag | cfg | m)
                for bucket, rows in zip(logs, [e, l, d, t]):
                    bucket.extend(x | tag for x in rows)
    for k, rows in zip(["episodes", "fills", "equity", "trace"], logs):
        pd.DataFrame(rows).to_parquet(out / (k + ".parquet"), index=False)
    tab = pd.DataFrame(results)
    tab.to_csv(out / "retention.csv", index=False)
    eq = pd.DataFrame(logs[2])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for v in "BCDE":
        u = eq[(eq.cost == 6) & (eq.variant == v)]
        ax[0].plot(u.day, u.equity, label=v)
    ax[0].tick_params(axis="x", rotation=40)
    ax[0].legend()
    ax[0].set_ylabel("Equity RUB")
    u = tab[tab.cost == 6].sort_values("episodes_retention", ascending=False)
    ax[1].scatter(u.episodes_retention, u.total_return)
    a = u.groupby("episodes_retention").total_return.max().sort_index(ascending=False)
    a = a[a > a.cummax().shift(fill_value=-np.inf)]
    ax[1].plot(a.index, a.values, "r.-")
    ax[1].set(xlabel="Episode retention", ylabel="B return, fraction")
    fig.tight_layout()
    fig.savefig(out / "equity_pareto.png")
    plt.close(fig)
    return tab


def clock_path(opt):
    from src.tradeflow import research_setup as setup
    return setup.folder6(ROOT,opt["ticker"])/"local_forecasts.parquet"


def notebook(stage, mode=None, rid=None, tf_id=None):
    """01 создаёт прогноз. 02 читает указатель только на успешный 01 своего режима."""
    from src.tradeflow import research_setup as setup
    opt=read(DIR/"config.json")
    mode=mode or opt.get("notebook_mode","baseline")
    ticker=setup.symbol() if mode!="smoke" else "TOY"
    print("Volatility 3",mode,ticker,clock.mode())
    key=DIR/"results"/f"last_{mode}_{ticker}_{clock.mode()}.json"
    config=DIR/"config.json"
    if mode=="full":
        from src.agents.tradeflow.mark8_rank import HOME, load
        from src.agents.tradeflow.mark8_volatility import export_input
        parent=HOME/"outputs"
        tf_id=tf_id or opt.get("tradeflow_run_id")
        if not tf_id:
            candidates=[p.parent for p in sorted(parent.glob("full_*/selection.json"), reverse=True)
                        if load(p).get(ticker)=="ready" and
                        load(p.parent/"run.json").get("session_contract")==clock.contract()
                        and load(p.parent/"run.json").get("development_end")==setup.settings()["development_end"]]
            if not candidates: raise FileNotFoundError(f"Для {ticker} сначала выполните 01 Mark 8")
            tf_id=candidates[0].name
        if not tf_id.startswith("full_") or Path(tf_id).name!=tf_id: raise ValueError("tradeflow_run_id")
        cfg=load(parent/tf_id/"run.json")
        clock.require(cfg,tf_id)
        if load(parent/tf_id/"selection.json").get(ticker)!="ready": raise ValueError("Тикер не готов в Mark 8")
        dest=parent/tf_id/ticker
        folder=dest/"volatility"
        if not load(dest/"fit/plan.json")["chosen"]:
            raise ValueError("Mark 8 выбрал отсутствие позиции. Нет активной стратегии для совместной проверки.")
        if not (folder/"vol_config.json").exists() and stage=="forecast":
            import tempfile
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                buf=Path(tmp)/"volatility"
                export_input(dest,cfg,ticker,buf,config)
                opts=load(buf/"vol_config.json")
                opts.update(input=(folder/"vol_input.json").relative_to(ROOT).as_posix())
                save(buf/"vol_config.json",opts)
                buf.rename(folder)
        config=folder/"vol_config.json"
        doc=load(folder/"vol_input.json")
        if doc["instrument"]!=ticker or any(r["tf_run_id"]!=tf_id for r in doc["folds"]):
            raise ValueError("Экспорт другого запуска Mark 8")
        print("Trade Flow",tf_id)
    if stage=="forecast":
        rid=main(mode,stage,config=config)
        save(key,dict(rid=rid,tf_id=tf_id))
        return rid
    if stage!="gate": raise ValueError(stage)
    if not rid:
        if not key.exists() or read(key)["tf_id"]!=tf_id:
            raise FileNotFoundError("Для выбранного тикера и режима выполните 01_horizon_forecasts.ipynb")
        rid=read(key)["rid"]
    require(Path(rid).name==rid and rid.startswith(mode+"_"),"Идентификатор запуска")
    dest=DIR/"results"/rid
    saved=read(dest/"config.json")
    marker=read(dest/"forecast_complete.json")
    require(marker["ticker"]==ticker and saved["session_contract"]==clock.contract(),"Другой тикер или выход")
    if mode=="baseline":
        meta,_=setup.strategy6(ROOT,ticker)
        require(saved["tf_run_id"]==meta["run_id"] and marker["forecast_sha"]==sha(clock_path(saved)),
                "Сменился Mark 6.4. Повторите 01.")
    if mode=="full": require(saved["input"]==read(config)["input"],"Сменился Mark 8. Повторите 01.")
    if (dest/"gate.lock").exists() and (dest/"summary.csv").exists():
        print("Уже рассчитано",dest)
        return rid
    return main(mode,"gate",rid,config=config)


def main(mode="smoke", stage="all", rid=None, config=DIR / "config.json"):
    if mode not in ("smoke","baseline","full") or stage not in ("all","forecast","gate"):
        raise ValueError("Недопустимый этап или режим Volatility Mark 3")
    opt = read(config) | dict(session_contract=clock.contract())
    if mode=="baseline":
        from src.tradeflow import research_setup as setup
        ticker = setup.symbol() if Path(config).resolve()==(DIR/"config.json").resolve() else opt["ticker"]
        lots=setup.settings()["lot_sizes"]
        if ticker not in lots: raise ValueError(f"{ticker} — задайте размер лота в Mark 8")
        opt.update(ticker=ticker,legacy_lot=lots[ticker])
        meta,_=setup.strategy6(ROOT,ticker)
        opt.update(tf_run_id=meta["run_id"])
    rid = rid or mode + "_" + uuid.uuid4().hex[:12]
    require(Path(rid).name == rid and rid.startswith(mode + "_"), "run id")
    dest = DIR / "results" / rid
    ticker, tape, folds = inputs(mode, opt)
    root = ROOT / "models/mark_8/volatility" / ticker / rid
    if stage != "gate":
        dest.mkdir(parents=True)
        root.mkdir(parents=True)
        save(dest / "config.json", opt)
    else:
        require(read(dest / "config.json") == opt, "config changed")
        if (dest / "gate.lock").exists():
            raise FileExistsError(f"Этап 02 уже выполнен для {rid}. См. {dest}")
        if (dest / "forecast_complete.json").is_file():
            marker=read(dest / "forecast_complete.json")
            require(marker["ticker"]==ticker and marker["folds"]==[x[0] for x in folds], "Другие прогнозы или даты")
            if mode=="baseline": require(marker["forecast_sha"]==sha(clock_path(opt)), "Изменились прогнозы 6.4")
    dates = [d for c, _ in folds for d in c["B"]]
    require(len(dates) == len(set(dates)), "overlapping B dates")
    tables = []
    for c, z in folds:
        k = "fold_" + str(c["fold_id"])
        require(Path(k).name == k, "fold")
        out = dest / k
        model = root / k
        if stage != "gate":
            out.mkdir()
            model.mkdir()
            z = forecast(mode, ticker, tape, c, z, opt, out, model)
        else:
            man = read(model / "manifest.json")
            require(
                man["fold"] == c
                and man["scores_sha256"] == sha(out / "scores.parquet"),
                "changed inputs",
            )
            for day, digest in man["raw_sha256"].items():
                t, p = tape[day]
                require(
                    hashlib.sha256(t.tobytes() + p.tobytes()).hexdigest() == digest,
                    "tape changed",
                )
            z = pd.read_parquet(out / "scores.parquet")
        if stage != "forecast":
            tables.append(gates(z, tape, c, opt, out, model))
    if stage=="forecast":
        save(dest/"forecast_complete.json",dict(ticker=ticker,folds=[x[0] for x in folds],
            forecast_sha=sha(clock_path(opt)) if mode=="baseline" else None))
    if tables:
        allrows = pd.concat(tables, ignore_index=True)
        joint = allrows[allrows.variant.isin(list("BCDE"))]
        joint.to_csv(dest / "joint_fold_comparison.csv", index=False)
        s = joint.groupby(["cost", "variant"]).agg(
            compounded=("total_return", lambda x: (1 + x).prod() - 1),
            worst=("total_return", "min"),
            worst_fold_dd=("drawdown", "min"),
            traded_days=("traded_days", "sum"),
            min_retention=("episodes_retention", "min"),
            min_episodes=("episodes", "min"),
        )
        s.to_csv(dest / "summary.csv")
        print(s)
        ok = (
            mode == "full"
            and len(tables) >= 3
            and all(set(c["B"]) <= set(tape) for c, _ in folds)
            and all(
                t.goal.dropna().size == 0
                or t.loc[t.variant == "C", "goal"].iloc[0] >= 0.7
                for t in tables
                if "goal" in t
            )
        )
        for cost in [6, 8, 12]:
            a, b = s.loc[cost, "B"], s.loc[cost, "C"]
            ok = (
                ok
                and b.compounded > a.compounded
                and b.worst >= a.worst
                and b.worst_fold_dd >= a.worst_fold_dd
                and b.min_retention >= 0.7
                and b.min_episodes >= opt["min_episodes"]
            )
        save(
            root / "decision.json",
            dict(
                mode=mode,
                champion="C" if ok else "B",
                challenger="B" if ok else "C",
                development_only=True,
                live_approved=False,
                run_id=rid,
                hashes={
                    str(x.relative_to(root)): sha(x)
                    for x in root.glob("*/*")
                    if x.is_file()
                },
            ),
        )
        (dest/"gate.lock").touch(exist_ok=False)
    print(mode, dest)
    return rid


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--mode", choices=["smoke", "baseline", "full"], default="smoke")
    a.add_argument("--stage", choices=["forecast", "gate", "all"], default="all")
    a.add_argument("--rid")
    a.add_argument("--config", default=DIR / "config.json")
    main(**vars(a.parse_args()))
