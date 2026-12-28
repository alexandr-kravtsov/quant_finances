import numpy as np, pandas as pd
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

N = 10**9


def features(t, p, d, horizons):
    """Same function for full day or completed tape prefix. No forward fill from future."""
    i = np.searchsorted(t, d, "right") - 1
    if (i < 0).any():
        raise ValueError("decision before first tick")
    l = np.log(p) * 1e4
    idx = (t[0] + 5 * N - 1) // (5 * N)
    grid = np.arange(idx, t[-1] // (5 * N) + 1, dtype=np.int64) * 5 * N
    out = {}
    for name, u, v in [
        ("event", t, l),
        ("clock", grid, l[t.searchsorted(grid, "right") - 1]),
    ]:
        j = u.searchsorted(d, "right") - 1
        sq = np.diff(v) ** 2
        if not len(v):
            for h in horizons:
                for suffix in ("", "_count", "_move"):
                    out[name + suffix + str(h)] = np.full(len(d), np.nan)
            out["ew_" + name] = np.full(len(d), np.nan)
            continue
        pref = np.r_[0, np.cumsum(sq)]
        for h in horizons:
            k = u.searchsorted(d - h * N, "right") - 1
            a = np.maximum(k, 0)
            b = np.maximum(j, 0)
            n = j - k
            rv = np.where(k >= 0, pref[b] - pref[a], np.nan)
            out[f"{name}{h}"] = rv
            out[f"{name}_count{h}"] = np.where(k >= 0, n, np.nan)
            out[f"{name}_move{h}"] = np.where(k >= 0, v[b] - v[a], np.nan)
            if h == horizons[0]:
                # causal exponential mean of squared increments over elapsed time
                ew = (
                    pd.Series(np.r_[0.0, sq])
                    .ewm(
                        times=pd.to_datetime(u, unit="ns"),
                        halflife=pd.Timedelta(seconds=h / 2),
                    )
                    .mean()
                    .values
                )
                out["ew_" + name] = np.where(k >= 0, ew[b] * n, np.nan)
    h = horizons[0]
    for s in horizons:
        out["ratio" + str(s)] = out["event" + str(s)] / (0.01 + out["clock" + str(s)])
        for k in ("event", "clock"):
            out[k + "_acc" + str(s)] = (out[k + str(s)] / s + 0.001) / (
                out[k + str(h)] / h + 0.001
            )
    return pd.DataFrame(out)


def labels(t, p, d, h):
    i = t.searchsorted(d, "right")
    a = i.clip(max=len(t) - 1)
    goal = t[a] + h * N
    j = t.searchsorted(goal)
    b = j.clip(max=len(t) - 1)
    ok = (i < len(t)) & (t[a] - d <= 5 * N) & (j < len(t)) & (t[b] - goal <= 5 * N)
    l = np.log(p) * 1e4
    diff = np.diff(l)

    def delta(x):
        c = np.r_[0, np.cumsum(x)]
        return c[b] - c[a]

    path = delta(abs(diff))
    er = np.divide(abs(l[b] - l[a]), path, out=np.zeros(len(d)), where=path > 0)
    grid = np.arange((t[0] + 5 * N - 1) // (5 * N), t[-1] // (5 * N) + 1, dtype=np.int64) * 5 * N
    v = l[t.searchsorted(grid, "right") - 1]
    c = np.r_[0, np.cumsum(np.diff(v) ** 2)]
    x = grid.searchsorted(t[a], "right")
    y = grid.searchsorted(t[b]) - 1
    rv = (l[b] - l[a]) ** 2
    m = x <= y
    r, s = x[m], y[m]
    rv[m] = (v[r] - l[a[m]]) ** 2 + c[s] - c[r] + (l[b[m]] - v[s]) ** 2
    ret = (p[b] / p[a] - 1) * 1e4
    z = pd.DataFrame(
        dict(clock=rv, event=delta(diff**2), er=er, ret=ret, absolute=abs(ret))
    )
    z.loc[~ok, :] = np.nan
    return z


def fit(X, Y, split, h, opts):
    train = (split == "train") & Y.ret.notna().values
    A = (split == "A") & Y.ret.notna().values
    if min(train.sum(), A.sum()) < 10:
        raise ValueError("insufficient resolved train/A")
    kw = dict(
        iterations=opts["iterations"],
        depth=opts.get("depth",5),
        learning_rate=opts.get("learning_rate",0.07),
        random_seed=opts.get("seed",53),
        thread_count=opts["threads"],
        verbose=False,
        allow_writing_files=False,
    )
    models = {}
    pred = {}
    alpha = {}
    for k in ["clock", "event"]:
        y = np.log(Y[k].values[train].clip(0.01))
        for kind, cols in [
            (
                "H",
                [
                    c
                    for c in X
                    if c
                    in [
                        f"{u}{s}{h}"
                        for u in ("clock", "event")
                        for s in ("", "_move", "_count")
                    ]
                    + ["ew_clock", "ew_event"]
                ],
            ),
            ("multi", list(X)),
        ]:
            cb = CatBoostRegressor(**kw).fit(X.loc[train, cols], y)
            models[k + kind] = (cols, cb)
            pred[k, kind] = np.exp(cb.predict(X[cols]))
        cols = [k + str(s) for s in opts["horizons"]]
        a = np.log(X[cols].clip(lower=0.01))
        med = a[train].median().fillna(0)
        reg = Ridge(alpha=opts.get('ridge_alpha',1.)).fit(a[train].fillna(med), y)
        models[k + "HAR"] = (cols, med, reg)
        pred[k, "HAR"] = np.exp(reg.predict(a.fillna(med)))
        ew = pred[k, "EWMA"] = X["ew_" + k].values
        cb = pred[k, "multi"]
        m = A & np.isfinite(ew)

        def loss(w):
            r = Y[k].values[m].clip(0.01) / (cb[m] * w + ew[m] * (1 - w)).clip(0.01)
            return np.mean(r - np.log(r) - 1)

        w = alpha[k] = min(opts.get("blend_weights",[0.25, 0.5, 0.75]), key=loss) if m.any() else 0.5
        pred[k, "blend"] = cb * w + ew * (1 - w)
        pred[k, "equal"] = (cb + ew) / 2
    y = Y.ret.values
    for name, value in [
        ("p_move_gt_cost", abs(y) > 6),
        ("p_long", y > 6 + 3 * y / 10000),
        ("p_short", -y > 6 + 3 * y / 10000),
        ("efficiency_pred", Y.er.values),
    ]:
        v = value[train]
        if np.unique(v).size == 1:
            models[name] = float(v[0])
            pr = np.full(len(X), float(v[0]))
        elif name == "efficiency_pred":
            models[name] = CatBoostRegressor(**kw).fit(X[train], v)
            pr = models[name].predict(X).clip(0, 1)
        else:
            models[name] = CatBoostClassifier(**kw).fit(X[train], v.astype(int))
            pr = models[name].predict_proba(X)[:, 1]
        pred[name, "multi"] = pr
    return pred, models, alpha


def metrics(y, preds, split):
    rows = []
    bins = []
    for part in ["A", "B"]:
        for (k, name), v in preds.items():
            val = {
                "p_long": y.ret > 6 + 3 * y.ret / 10000,
                "p_short": y.ret < -6 + 3 * y.ret / 10000,
                "p_move_gt_cost": y.absolute > 6,
                "efficiency_pred": y.er,
            }.get(k, y.get(k))
            ok = (split == part) & y.ret.notna().values & np.isfinite(v)
            a = val.values[ok].astype(float)
            b = v[ok]
            row = dict(
                period=part,
                target=k,
                model=name,
                n=len(a),
                eligible=int(((split == part) & y.ret.notna().values).sum()),
            )
            rows.append(row)
            if not len(a):
                continue
            if k.startswith("p_"):
                row.update(
                    brier=np.mean((a - b) ** 2),
                    auc=roc_auc_score(a, b) if np.unique(a).size > 1 else np.nan,
                )
                for i in range(10):
                    m = np.minimum(9, (b * 10).astype(int)) == i
                    if m.any():
                        bins.append(
                            dict(
                                period=part,
                                target=k,
                                bin=i,
                                n=m.sum(),
                                prediction=b[m].mean(),
                                observed=a[m].mean(),
                            )
                        )
            else:
                row["spearman"] = (
                    spearmanr(a, b).statistic if np.ptp(a) * np.ptp(b) > 0 else np.nan
                )
                if k == "efficiency_pred":
                    row["mae"] = np.mean(abs(a - b))
                    continue
                for eps in [0.01, 1e-8]:
                    r = a.clip(eps) / b.clip(eps)
                    row["qlike_" + str(eps)] = np.mean(r - np.log(r) - 1)
                    if eps == 0.01:
                        row["log_mae"] = np.mean(abs(np.log(r)))
    return pd.DataFrame(rows), pd.DataFrame(bins)


def predict_snapshot(tf, t, p, manifest, models, choice):
    """Reference prefix adapter. Input must end at complete decision group."""
    h = manifest["fold"]["H_seconds"]
    d = tf["decision_ts_ns"]
    if (
        tf["H_seconds"] != h
        or tf["fold_id"] != manifest["fold"]["fold_id"]
        or tf["instrument"] != manifest["instrument"]
    ):
        raise ValueError("TF mismatch")
    if not len(t) or t[-1] != d or not np.isclose(p[-1], tf["price_observed"]):
        return None
    X = features(t, p, np.array([d]), manifest["horizons"])[manifest["feature_order"]]
    result = {
        k: tf[k]
        for k in (
            "event_id",
            "instrument",
            "session_date",
            "decision_ts_ns",
            "fold_id",
            "H_seconds",
            "cost_model_id",
        )
    }
    for k in ["clock", "event"]:
        if k == "event":
            choice = manifest["event_choice"]
        ew = X["ew_" + k].iloc[0]
        if choice == "HAR":
            cols, med, reg = models[k + "HAR"]
            rv = np.exp(reg.predict(np.log(X[cols].clip(lower=0.01)).fillna(med))[0])
        else:
            cols, cb = models[k + ("H" if choice == "H" else "multi")]
            rv = np.exp(cb.predict(X[cols])[0])
            if choice == "EWMA":
                rv = ew
            if choice in ("equal", "blend"):
                w = 0.5 if choice == "equal" else manifest["weights"][k]
                rv = w * rv + (1 - w) * ew
        result["sigma_" + k + "_bps"] = float(np.sqrt(rv))
    for k in ["p_long", "p_short", "p_move_gt_cost", "efficiency_pred"]:
        m = models[k]
        result[k] = (
            m
            if isinstance(m, float)
            else float(
                m.predict(X)[0].clip(0, 1)
                if k == "efficiency_pred"
                else m.predict_proba(X)[0, 1]
            )
        )
    return dict(
        result,
        model_id=manifest["model_sha256"],
        available_ts_ns=d,
        schema_version=1,
        ready=bool(
            np.isfinite(
                [result["sigma_" + k + "_bps"] for k in ["clock", "event"]]
            ).all()
        ),
    )
