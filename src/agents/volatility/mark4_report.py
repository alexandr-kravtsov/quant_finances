"""Audit tables are streamed to Parquet in fragments. No external configuration."""

import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib import pyplot as plt
from .mark4_audit import NAMES

KEYS = ["scope", "branch", "fold", "scenario", "risk_mode", "cost"]


def contrasts(z):
    x = z.reindex(columns=NAMES).copy()
    x["C-B"] = x.vol - x.unchanged
    x["E-D"] = x.vol_state - x.grid_A
    x["interaction"] = x["E-D"] - x["C-B"]
    x["wait-B"] = x.wait_full - x.unchanged
    x["ready-D"] = x.ready_state - x.grid_A
    x["C-wait"] = x.vol - x.wait_full
    x["E-ready"] = x.vol_state - x.ready_state
    return x


class Report:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True)
        self.ctx = {}
        self.log = []
        self.lat = []
        self.metrics = []
        self.daily = []
        self.parts = {}
        self.sample = None
        self.ready = []
        self.pairs = {}
        self.samples = {}
        self.instruments = []
        self.quote_checks = []
        self.matches = {}

    def latency(self, stage, v):
        if len(v):
            self.lat.append(
                self.ctx
                | dict(
                    stage=stage,
                    n=len(v),
                    **dict(zip(["median_ms", "p95_ms", "p99_ms"], np.percentile(v, [50, 95, 99]))),
                )
            )

    def put(self, k, x):
        if not len(x):
            return
        x = x.assign(**self.ctx)
        if "instrument" not in x:
            x["instrument"] = self.ctx["scope"]
        if self.ctx["scope"] == "portfolio":
            for field in ("model_version", "vol_version", "run_id", "rid", "fold"):
                x[field] = (
                    x.instrument.map(dict(zip(self.instruments, self.ctx[field].split("+"))))
                    if field != "fold"
                    else self.ctx[field]
                )
        if "event_id" not in x:
            raise ValueError("missing event id " + k)
        x["schema_version"] = 1
        x["seq"] = x.get("seq", np.arange(len(x)))
        x["parent_id"] = x.get(
            "parent_id", x.get("order_id", x.event_id) if k == "fills" else x.event_id
        )
        x["session_msk"] = x.day
        if k == "fills" and "available_ns" in x:
            x["session_msk"] = (
                pd.to_datetime(x.available_ns, unit="ns", utc=True)
                .dt.tz_convert("Europe/Moscow")
                .dt.strftime("%Y-%m-%d")
            )
        for field in ["decision_ts_ns", "filled_ts_ns", "submitted_ns", "entry_ns", "entry_ts_ns", "t"]:
            if field in x:
                x["event_ns"] = x[field]
                break
        if "available_ns" not in x:
            x["available_ns"] = x.get(
                "received_ns",
                x.get("available_ts_ns", x.get("exit_ns", x.get("exit_ts_ns", x.event_ns))),
            )
        x["fold"] = x.fold.astype(str)
        paths = self.parts.setdefault(k, [])
        f = self.path / f".{k}_{len(paths)}.parquet"
        x.to_parquet(f, index=False, compression="zstd")
        paths.append(f)

    def stats(self, d, f, ep, t, start, dd):
        self.daily.append(d.assign(**self.ctx))
        fees = f.fee.sum() if len(f) else 0
        turn = (f.delta_lots.abs() * f.price * f.lot_size).sum() if len(f) else 0
        a = ep[ep.closed] if "closed" in ep else ep
        self.metrics.append(
            self.ctx
            | dict(
                days=len(d),
                compound=(1 + d.daily_return).prod() - 1,
                net=d.equity.iloc[-1] - start,
                fees=fees,
                turnover=turn,
                friction=f.friction.sum() if "friction" in f else 0,
                episodes=len(a),
                win_rate=(a.net > 0).mean() if len(a) else np.nan,
                avg=a.net.mean() if len(a) else np.nan,
                fills=len(f),
                denied=t.denied.sum() if len(t) else d.denied.sum(),
                residual=d.residual.iloc[-1] if "residual" in d else abs(d.final_lots.iloc[-1]),
                drawdown=dd,
                initial=start,
                unavailable=(
                    1 - t.loc[t.is_signal.eq(True), "vol_ok"].eq(True).mean()
                    if "is_signal" in t
                    else np.nan
                ),
            )
        )
        if self.ctx["scenario"] in ("base", "Mark8") and self.ctx["variant"] in (
            "vol",
            "wait_full",
            "vol_state",
            "ready_state",
        ):
            pair = "C" if self.ctx["variant"] in ("vol", "wait_full") else "E"
            key = tuple(self.ctx[k] for k in KEYS) + (pair,)
            z = (
                f[["event_id", "filled_ts_ns", "delta_lots", "price", "fee"]].reset_index(drop=True)
                if len(f)
                else pd.DataFrame()
            )
            if key in self.matches:
                old = self.matches.pop(key)
                self.quote_checks.append(
                    dict(zip(KEYS, key))
                    | dict(pair=pair, identical=z.equals(old), first_count=len(old), second_count=len(z))
                )
            else:
                self.matches[key] = z
        if (
            self.ctx["variant"] == "vol_state"
            and self.ctx["cost"] == 6
            and self.ctx["scope"] != "portfolio"
        ):
            if len(t) and self.sample is None and self.ctx["branch"] == "causal":
                self.sample = t.copy()
            if len(f) and self.ctx["scope"] not in self.samples:
                self.samples[self.ctx["scope"]] = f.copy()
        if not len(t) or self.ctx["scenario"] not in ("base", "Mark8"):
            return
        # Compare identical ready event IDs. Assign the change until the next decision to the current interval.
        x = t[t.is_signal.eq(True)].copy() if "is_signal" in t else t.iloc[:0].copy()
        if not len(x):
            return
        eq = x.equity if "equity" in x else x.equity_at_signal
        x["change"] = eq.groupby(x.day).shift(-1).fillna(x.day.map(d.set_index("day").equity)) - eq
        x["changed"] = x.result.isin(["submitted", "filled"]).astype(int)
        ix = ["day", "event_id"]
        x = x[x.vol_ok.eq(True)].set_index(ix)[["change", "changed"]]
        key = tuple(self.ctx[k] for k in KEYS)
        group = self.pairs.setdefault(key, {})
        group[self.ctx["variant"]] = x
        if set(NAMES) <= set(group):
            joint = pd.concat(group, axis=1, join="inner")
            if len(joint):
                base = joint.groupby(level=0).sum()
                delta = contrasts(base.xs("change", axis=1, level=1))
                delta["events"] = joint.groupby(level=0).size()
                delta = delta.join(contrasts(base.xs("changed", axis=1, level=1)).add_suffix("_changes"))
                self.ready.append(delta.reset_index().assign(**dict(zip(KEYS, key))))
            del self.pairs[key]

    def parquet(self, k):
        files = self.parts.get(k, [])
        if not files:
            pd.DataFrame(
                columns=[
                    "event_id",
                    "instrument",
                    "run_id",
                    "day",
                    "event_ns",
                    "available_ns",
                    "seq",
                    "parent_id",
                    "model_version",
                    "schema_version",
                ]
            ).to_parquet(self.path / (k + ".parquet"))
            return
        schema = pa.unify_schemas(
            [pq.read_schema(f).remove_metadata() for f in files], promote_options="permissive"
        )
        with pq.ParquetWriter(self.path / (k + ".parquet"), schema, compression="zstd") as w:
            for f in files:
                a = pq.read_table(f)
                w.write_table(
                    pa.Table.from_arrays(
                        [
                            (
                                a[c.name].cast(c.type)
                                if c.name in a.column_names
                                else pa.nulls(len(a), type=c.type)
                            )
                            for c in schema
                        ],
                        schema=schema,
                    )
                )
                f.unlink()

    def charts(self, m, d):
        pics = []
        shown = d[(d.cost == 6) & d.scenario.isin(["base", "Mark8"]) & d.scope.ne("portfolio")]
        for scope, g in shown.groupby("scope"):
            priority = g[g.branch == "causal"]
            b = (priority if len(priority) else g).iloc[0]
            x = g[(g.branch == b.branch) & (g.risk_mode == b.risk_mode)]
            u = m[
                (m.cost == 6)
                & (m.scope == scope)
                & (m.risk_mode == b.risk_mode)
                & (m.scenario == b.scenario)
            ]
            if x.empty or u.empty:
                continue
            fig, ax = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")
            for name, h in x.groupby("variant", sort=False):
                equity = np.r_[1.0, (1 + h.sort_values("day").daily_return).cumprod()]
                ax[0, 0].plot(equity * u.initial.iloc[0], marker=".", label=name)
                ax[0, 1].plot(100 * (equity / np.maximum.accumulate(equity) - 1), marker=".", label=name)
            ax[0, 0].legend(fontsize=8)
            ax[0, 0].set_title("Капитал по дневным доходностям, ₽")
            ax[0, 1].set_title("Просадка по итогам дня, %")
            t = self.sample
            if t is not None and b.branch == "causal" and t.instrument.iloc[0] == scope:
                ax[1, 0].step(range(len(t)), t.target.ffill(), label="Цель", where="post")
                ax[1, 0].step(range(len(t)), t.q_before, label="Факт до решения", where="post")
                ax[1, 0].legend()
                ax[1, 0].set_title("Первый блок E, лоты по решениям")
            elif scope in self.samples:
                ax[1, 0].step(range(len(self.samples[scope])), self.samples[scope].q_after, where="post")
                ax[1, 0].set_title("E, первый журнал исполнений, лоты. Цели недоступны")
            else:
                ax[1, 0].set_title("Нет исполнений")
            data = u.groupby("variant", sort=False)[["denied", "fees", "friction", "net"]].sum()
            data.denied.plot.bar(ax=ax[1, 1], rot=20, color="#ba6137")
            ax[1, 1].set_title("Отклонённые намерения")
            data[["fees", "friction"]].rename(
                columns={"fees": "Комиссия", "friction": "Отклонение цены"}
            ).plot.bar(ax=ax[2, 0], stacked=True, rot=20)
            data.net.plot.bar(ax=ax[2, 1], rot=20, color="#168471")
            ax[2, 0].set_title("Расходы по блокам, ₽")
            ax[2, 1].set_title("Суммарный результат блоков после затрат, ₽")
            for a in ax.flat:
                a.set_xlabel("")
                a.grid(axis="y", alpha=0.2)
                a.spines[["top", "right"]].set_visible(False)
            fig.suptitle(
                f"{scope} · {b.branch} · {b.risk_mode} · 6 б.п. · {'искусственные данные' if scope=='SYN' else 'исследование'}"
            )
            file = f"audit_{scope}.png"
            fig.savefig(self.path / file, dpi=125)
            plt.close(fig)
            pics.append(f"![{scope}]({file})")
        return "\n\n".join(pics)

    def finish(self, error, mode, opt):
        path = self.path
        if error:
            import math

            def clean(x):
                if isinstance(x, dict):
                    return {str(k): clean(v) for k, v in x.items()}
                if isinstance(x, (list, tuple)):
                    return [clean(v) for v in x]
                if isinstance(x, np.generic):
                    return clean(x.item())
                if isinstance(x, float) and not math.isfinite(x):
                    return None
                return x

            (path / "first_difference.json").write_text(
                json.dumps(clean(error), ensure_ascii=False, indent=2, default=str), encoding="utf8"
            )
        for k in ["events", "decisions", "orders", "fills", "episodes"]:
            self.parquet(k)
        m = pd.DataFrame(self.metrics)
        d = pd.concat(self.daily, ignore_index=True) if self.daily else pd.DataFrame(columns=["day"])
        r = pd.DataFrame(self.log)
        if len(m):
            m["fold"] = m.fold.astype(str)
        if "exit_at" in d:
            scope = d[d.branch.isin(["history", "csv"])].drop_duplicates(["scope", "day"])
            for a in scope.to_dict("records"):
                self.log.append(
                    dict(
                        stage="historical_exit",
                        scope=a["scope"],
                        day=a["day"],
                        reason=str(a["exit_at"]),
                        rule=a["exit_rule"],
                    )
                )
            r = pd.DataFrame(self.log)
        ready = pd.concat(self.ready, ignore_index=True) if self.ready else pd.DataFrame()
        for k, x in [
            ("folds", m),
            ("equity", d),
            ("latency", pd.DataFrame(self.lat)),
            ("reconciliation", r),
            ("ready", ready),
            ("warmup_fills", pd.DataFrame(self.quote_checks)),
        ]:
            (x if len(x) else pd.DataFrame(columns=["status"])).to_csv(path / (k + ".csv"), index=False)
        pics = ""
        effect = "Нет сопоставимых дней"
        if len(m):
            idx = KEYS + ["day"]
            z = contrasts(d.pivot(index=idx, columns="variant", values="net"))
            z.to_csv(path / "effects.csv")
            stairs = m[m.scenario.str.match(r"^\d\d_")].copy()
            stairs["increment_net"] = stairs.groupby(
                ["scope", "fold", "risk_mode", "cost", "variant"]
            ).net.diff()
            stairs.to_csv(path / "stress.csv", index=False)
            daily = d[d.scenario.isin(["base", "Mark8"])].copy()
            group = ["scope", "branch", "risk_mode", "cost", "variant"]
            summary = daily.groupby(group, as_index=False).agg(
                days=("day", "size"), compound=("daily_return", lambda x: (1 + x).prod() - 1)
            )
            aggregate = (
                m[m.scenario.isin(["base", "Mark8"])]
                .groupby(group, as_index=False)
                .agg(
                    episodes=("episodes", "sum"),
                    fees=("fees", "sum"),
                    fills=("fills", "sum"),
                    worst_dd=("drawdown", "min"),
                )
            )
            summary = summary.merge(aggregate, on=group)
            summary.to_csv(path / "summary.csv", index=False)
            contrasts(
                summary.pivot(
                    index=["scope", "branch", "risk_mode", "cost"], columns="variant", values="compound"
                )
            ).to_csv(path / "contribution.csv")
            casts = []
            for _, row in m[m.cost.eq(6) & m.scenario.isin(["base", "Mark8"])].iterrows():
                for rate in opt["costs"]:
                    casts.append(
                        {k: row[k] for k in KEYS + ["variant"]}
                        | dict(
                            fixed_qty_cost=rate,
                            net_at_fixed_fills=row.net + row.fees - row.turnover * rate / 20000,
                        )
                    )
            pd.DataFrame(casts).to_csv(path / "fixed_fills.csv", index=False)
            paired = contrasts(
                summary[summary.cost.eq(6)].pivot(
                    index=["scope", "branch", "risk_mode"], columns="variant", values="compound"
                )
            ).dropna(subset=["interaction"])
            if len(paired):
                effect = "При 6 б.п. за оборот " + " · ".join(
                    f"{s} ({branch}, {risk}), C−B {100*x['C-B']:+.2f} п.п., E−D {100*x['E-D']:+.2f} п.п."
                    for (s, branch, risk), x in paired.iterrows()
                )
            if not error:
                pics = self.charts(m, d)
        else:
            for f in ["stress", "summary", "effects", "contribution", "fixed_fills"]:
                pd.DataFrame(columns=["status"]).to_csv(path / (f + ".csv"), index=False)
        stages = set(r.get("stage", []))
        bad = " [Первое расхождение](first_difference.json)" if error else ""
        forecast = r[r.stage.eq("forecast")] if "forecast" in stages else pd.DataFrame()
        partial = "missing" in stages
        cash = r[r.stage.eq("cash")] if "cash" in stages else pd.DataFrame()
        title = (
            "Остановлено" + bad
            if error
            else (
                "FLAT, открытий нет"
                if "FLAT" in stages and not len(m)
                else "Неполные данные" if partial else "Локальная сверка"
            )
        )
        msg = "Доступны не все исходные сообщения. Полноту подтвердить нельзя"
        if "tape" in stages:
            msg = f"Необъяснённых потерь по обработанным этапам — {int(r.lost.sum())}. Незавершённых групп с сигналом — {int(d.incomplete.sum())}. Максимум рабочих заявок на границе дня — {int(d.working.max())}"
            if "observed_close" in r:
                msg += f". Сессий без подтверждённого окна закрытия — {int(r.observed_close.eq(False).sum())}"
            if partial:
                msg += ". Покрытие неполное"
        match = "Нет рыночной сверки"
        if len(cash):
            match = f"Проверено {int(cash.accepted.sum())} исполнений во всех вариантах и ставках. Позиции, комиссии и дневной капитал по журналам совпали"
        if "tape" in stages:
            match = (match + ". " if len(cash) else "") + "Локальная книга проверена вторым расчётом"
        if "FLAT" in stages:
            match += ". Для FLAT открытий не найдено"
        pred = "Прогнозы не проверены"
        if len(forecast):
            pred = (
                f"В пределах допусков для {int(forecast.accepted.sum())} событий. Средняя доля неготовых по блокам {forecast.unavailable.mean():.2%}"
                if forecast.weights.eq(True).all()
                else "Проверена только доставка записанных сигналов для блоков без весов"
            )
        if error:
            pred = msg = match = effect = "Сверка остановлена"
        elif effect.endswith("."):
            effect = effect[:-1]
        synthetic = (
            "Искусственная лента SYN. Рыночных выводов нет."
            if "SYN" in opt["runs"]
            else (
                "Один день не даёт оценку доходности."
                if mode == "check"
                else "Результаты относятся только к выбранным дням B."
            )
        )
        report = f"""# Volatility Mark 4 · {title}

{synthetic} Режим {mode}, выход в истории {opt['exit_mode']}. Настоящий риск не проверен. Демо не допущено.

1. **Прогнозы.** {pred}. [Сверка](reconciliation.csv) и [события](events.parquet).{bad}
2. **Сообщения.** {msg}. [Этапы и причины](reconciliation.csv), [задержки](latency.csv).{bad}
3. **Позиции и деньги.** {match}. [Капитал и остатки](equity.csv), [исполнения](fills.parquet), [позиции](episodes.parquet).{bad}
4. **Фильтр после затрат.** {effect}. [Дневные разницы в рублях](effects.csv), [готовые события](ready.csv), [по блокам](folds.csv), [итог](summary.csv), [сценарии](stress.csv), [вклад прогрева](contribution.csv), [сопоставление исполнений](warmup_fills.csv), [те же исполнения при иных ставках](fixed_fills.csv).{bad}
5. **Риск.** [Контрольный пример H1](synthetic_h1.csv), [решения](decisions.parquet) и [заявки](orders.parquet). Allocator и Ledger в этом прогоне не участвовали.{bad}

Trade Flow отбирался на совокупности B. Это повтор разработки. Пороги фиксированы по A. Исторический выход может зависеть от конца записи. В имитации таймер работает по МСК. Следующая сделка даёт условную цену без гарантии исполнения. Без аппаратных меток задержки заданы в ноутбуке. Подробный эталон действий доступен при trace=True. Доходности перемножаются, каждый блок начинает независимый опыт. Пустая таблица означает отсутствие соответствующей проверки. Для CSV доступна только сверка журнала денег. В ready.csv учтены изменения капитала от текущего решения до следующего на общих готовых событиях. Это условная разбивка, на неё влияют уже открытые позиции.

{pics}
"""
        (path / "report.md").write_text(report, encoding="utf8")
        print(title, path / "report.md")
