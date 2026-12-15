# JERICHON — Trades Dependencies: дорожная карта

**Статус:** проект исследования; реализация не начата. Эта папка предназначена для будущего переиспользуемого модуля `src/trades_dependencies/`, а не для ещё одной версии конкретной стратегии. Никакого изменения торговых сигналов на основании настоящего документа.

## 1. Зачем нужен независимый анализ сделок

После обучения и причинного бэктеста мы располагаем последовательностью фактически смоделированных исполнений, а не только точками equity curve. Хотим выяснить, существуют ли повторяемые закономерности в *результатах уже закрытых эпизодов*, где стратегия зарабатывает, в каких рыночных состояниях теряет деньги, какие ошибки связаны с прогнозом, а какие — с исполнением. Особенно важно проверить гипотезу о сериях убытков/прибылей и отличить её от случайных серий и общего рыночного режима.

Отдельный модуль не должен зависеть от CatBoost, Order Flow, конкретного тикера, брокера или модели принятия решений. Его вход — стандартизированные журналы, его выход — диагностика с оценкой неопределённости. Решение изменять размер позиции, останавливать стратегию или использовать meta-model относится к последующему исследованию и Portfolio/Risk/Execution Agent.

**Текущая база:** `research/tradeflow/mark_6/outputs/mark_6_4/<ticker>/audit/{train,validation,test}_{fills,episodes}.csv`. Mark 6.4 — бывший Mark 6.6. Например, опубликованный `audit_summary.csv` для ROSN показывает 29 эпизодов на историческом Test, медиану удержания 12 981 с (3,61 ч), 4 исполнения с 23:00 МСК или позднее, 0 overnight; это подтверждает необходимость разделять горизонт прогноза, длительность позиции и время исполнения. Это историческое исследование, а не независимый тест. Не следует считать 29 эпизодов достаточной выборкой для закономерности по сериям.

## 2. Контракт данных: что анализируется

Три уровня: рыночные сделки (tape), собственные исполнения (fills), завершённые торговые эпизоды (episodes). Эпизод — период одной знаковой позиции от открытия до полного закрытия/разворота. Частичные изменения не являются независимыми ставками. Разворот — закрытие старого и открытие нового эпизода с раздельной аллокацией комиссии. Поддержать FIFO round trips отдельно, не подменять ими episode semantics.

| Таблица | Минимальные поля | Дополнительные поля |
|---|---|---|
| `fills` | run_id, strategy_id, instrument, order_id/fill_id, decision_ts, fill_ts, price, delta_qty, qty_before/after, fee, equity | BBO, expected_price, latency, order_type, partial/reject, venue |
| `episodes` | episode_id, run_id, instrument, side, entry/exit_ts, gross/net_pnl, fees, initial_equity, duration_sec, exit_reason | entry_vwap, exit_vwap, notional, exposure, MFE, MAE, maximum margin |
| `decisions` | timestamp, model_id, target_exposure, position_before, signal, P(up/flat/down), mu_bps | uncertainty, strategic/active horizon, regime probabilities, reasons for no entry |
| `market_context` | timestamp, price, volume, TFI, activity, regime ID, causal availability time | mid, spread, depth, volatility, session/time-of-day, instrument tick/lot/multiplier |
| `sessions` | trading_day, calendar_date, observed_start/end, completeness, timezone | exchange calendar, interruptions, contract roll |

Различать фактическое исполнение, синтетическое исполнение и paper; никогда не смешивать. Все времена UTC плюс представление Europe/Moscow; дата сессии из календаря. Для фьючерса PnL считать по спецификации контракта (шаг и стоимость шага, множитель, вариационная маржа), а не как для акции. Суммы в рублях, доходность в долях, явно обозначенные bps/проценты. Для существующего Mark 6.4 написать адаптер, не требовать несуществующих полей: недостающие данные — `UNKNOWN`, а не нули.

Сверки: `equity_end - equity_start = gross - fees - other_costs`; сумма episode PnL равна net PnL при flat EOD; sign short отрицательный; суммы комиссий по частям разворота совпадают с fill; порядок событий, дубли, отсутствие overnight, закрытие в 23:00 МСК и пропуски рыночных данных. Проверять цену до/после решения и реальное время доступности; не приписывать качество fill последующей удачной цене.

## 3. Этап 1 — описательный tear sheet и графики

- Long/Short отдельно: число эпизодов, hit rate, median/mean net PnL, expectancy в рублях и bps к первоначальному equity и notional (не смешивать знаменатели), average win/loss, profit factor, turnover, fees, доля прибыли крупнейших эпизодов и дней, quantiles, tail losses. Дни без сделки сохранять.
- Время удержания, время между входами, доля времени в позиции (интеграл экспозиции по времени, не доля событий), размер позиции и дрейф плеча. PnL на час риска; распределения по часу МСК, дню недели, направлению и причине закрытия; отдельные срезы по тикеру, модели, версии, fold и рыночным условиям.
- Equity по всем исполненным событиям и по дневному mark-to-market, drawdown и его длительность, вклад gross/fees/slippage. При открытой позиции equity должен изменяться и между fills; нужна цена на каждом наблюдаемом шаге, не только fill points. Максимальная просадка по tape/mid может быть хуже close-to-close.
- Графики полной наблюдаемой сессии: цена и цветовые зоны причинных режимов, точки входа/выхода с направлением, стрелки частичных добавлений/уменьшений, signed exposure, net cumulative PnL, TFI, activity, прогнозы/вероятности. Выбирать дни хронологически и заранее заданные extreme cases; не показывать только красивые примеры. Для каждого эпизода сохранять ссылку на окно контекста.
- Проверка качества режима: state age на входе, длительность и число переходов во время позиции, state на выходе, доли времени по вероятностным состояниям. Экономическое имя режима не присваивать по будущему PnL.

Публичный образец — [Quantopian pyfolio: round-trip tear sheet](https://quantopian.github.io/pyfolio/notebooks/round_trip_tear_sheet_example/), [реализация round_trips.py](https://github.com/quantopian/pyfolio/blob/master/pyfolio/round_trips.py). Полезны именно структура отчёта, разделение Long/Short, длительность и агрегирование. Не утверждаем, что этот инструмент использует конкретный успешный фонд сегодня.

## 4. Этап 2 — серийные зависимости, streaks и устойчивость

### 4.1 Вопросы, которые действительно проверяем

1. Зависит ли знак результата эпизода i от знака предыдущего *завершённого* эпизода? Зависит ли величина net return? Имеет ли значение длина предыдущей серии? Как меняется результат после прибыли/убытка в зависимости от рыночного режима?
2. Существуют ли кластеризация больших потерь, чередование результатов, длительные серии, autocorrelation абсолютных доходностей? Сохраняются ли они после контроля направления, размера позиции, тикера, времени дня, режима, волатильности и комиссии?
3. Присутствует ли общий фактор дня: например, пять убыточных эпизодов в одном плохом режиме, а не пять независимых неудач? Сколько эффективных независимых наблюдений вообще есть?

### 4.2 Нулевая гипотеза и методы

- Создать последовательности net PnL, net return на фиксированный risk/notional, sign (win/loss/zero) и |return|; обрабатывать нули отдельно, а не включать автоматически в выигрыши. Упорядочивать по **exit_ts / фактическому моменту доступности результата**. При совпадающих timestamp использовать стабильные IDs; пересекающиеся эпизоды разных стратегий не считать одной последовательностью.
- Transition matrix win/loss, P(win | previous loss), P(win | previous win), разница вероятностей и доверительные интервалы. Длина streak и вероятность следующего результата по streak; группы 1, 2, 3, 4+ только при достаточном n; не выбирать порог после просмотра Test.
- Wald–Wolfowitz runs test для последовательности знаков при допустимой IID null; симулированное распределение количества и максимальной длины серий при той же доле выигрышей. Даже при независимых сделках серии из пяти возможны. Не делать вывод «после 5 потерь обязана прийти прибыль».
- ACF/PACF по порядку эпизодов и ACF дневных returns; Ljung–Box на заранее заданных малых лагах, также по |return|; report effect size, n, p-value, interval. Лаг по эпизодам не равен лагу в секундах; дополнить анализом календарного времени и фиксированных time bins.
- Сравнить IID shuffle (как простейший контроль) с permutation внутри сопоставимых дней/режимов и block bootstrap по **целым дням или последовательным блокам дней**. Последний нужен, чтобы не разрушать внутридневную зависимость. Проверять чувствительность к длине блока; стационарность — допущение, при drift использовать локальные окна и stratification. Не переносить ночные разрывы как обычные равные интервалы.
- Смешанная логистическая/регрессионная модель: outcome ~ previous outcome + streak length + regime probs + volatility + side + time + exposure + strategy/ticker; day-clustered errors или hierarchical shrinkage. Conditional effect должен пережить контроль общих причин, а не быть следствием того, что стратегия постоянно в рынке.
- Множественные гипотезы: заранее фиксировать family of tests, Benjamini–Hochberg FDR как исследовательскую диагностику при подходящих предпосылках, более консервативные поправки при сложной зависимости. Подтверждение на свежих датах. Сохранить число проверенных вариантов, а не только удачные.

**Минимальный вывод:** график последовательности эпизодов (цвет net gain/loss), ACF с bootstrap intervals, transition heatmap с counts, распределение streaks против null, P(next win | streak) с intervals и coverage, таблица conditional effects по folds. Если данных мало, вывод `insufficient evidence`, не обещание серий.

Источники: [Lo, The Statistics of Sharpe Ratios (2002)](https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios) — автокорреляция влияет на годовой Sharpe и ранжирование; [Politis & Romano, The Stationary Bootstrap (1994)](https://doi.org/10.1080/01621459.1994.10476870); [statsmodels Ljung–Box](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html); [runs-test implementation](https://github.com/statsmodels/statsmodels/blob/main/statsmodels/sandbox/stats/runs.py).

## 5. Этап 3 — MAE/MFE, markouts и качество исполнения

- Maximum Favorable/Adverse Excursion: для Long рост/падение от входа, для Short наоборот; считать по наблюдаемой ценовой траектории, а для частичных позиций — по пути mark-to-market всего эпизода с учётом реализованной части, комиссии и изменения qty. Не брать только high/low цены при меняющейся позиции. Отдельно price-based и capital-based меры.
- MAE/MFE scatter, realized profit vs MFE, profit capture ratio (только MFE>0; не считать бесконечность), time-to-MFE/MAE, доля возврата прибыли перед выходом, duration vs outcome. Right-censor на границе сессии/пропуске данных; survival analysis для времени до защитного выхода, конкурирующие события SL/TP/EOD. Не трактовать MAE/MFE будущего эпизода как online-признак.
- Markout после решения/исполнения через 5/15/30/60/300/900 с, side-adjusted; если нет следующего валидного тика — missing, не продлевать незаметно. Separate gross markout vs net fill costs; сравнить next-trade proxy с BBO и paper/live fill. Для фьючерса — basis и roll.
- Implementation shortfall: цена в момент решения, цена fill, unfilled quantity/opportunity cost, комиссии брокера и биржи, spread, slippage/impact, latency. Это поможет отделить ошибку Direction/Order Flow от проблем исполнения. В Mark 6 нет полноценного BBO: не выдавать proxy за измеренный slippage.
- Matched controls: события без входа с сопоставимым временем, regime, volatility, activity и direction; сравнение forward markouts без выбора по будущему PnL. Для контрфактической стратегии нужен отдельный causal replay, а не переписывание текущего ledger задним числом.
- Эксперименты с SL/TP, trailing stop, timed exit и partial reduction только в development folds. Trigger на доступной цене, fill позднее; stop не гарантирует цену. Не выбирать барьеры по лучшей MFE исторического Test.

Методология TCA: [Perold (1988), The Implementation Shortfall: Paper versus Reality, DOI](https://doi.org/10.3905/jpm.1988.409150). Это опубликованная идея, а не заявление о закрытой практике конкретного фонда.

## 6. Этап 4 — зависимости как вход meta-model, только если подтверждены

После описательной диагностики заранее сформулировать несколько маленьких гипотез: например, прогноз P(loss | последние k закрытых эпизодов, текущий regime, volatility) или ожидаемый net markout после сигнала. Входы — только уже доступные результаты предыдущих закрытий, causal market context, не исход открытой позиции. Варианты: logistic/ridge как контроль, CatBoost, survival model, hierarchical pooled model с ticker/strategy effects. Для высокой частоты можно позже проверить self-exciting point process (Hawkes) интенсивности сигналов/убытков, но не путать clustering executions и причинную зависимость PnL.

Сначала offline walk-forward: baseline без истории сделок, +previous outcome, +streak, +market context, +все признаки. Calibration/reliability, Brier/logloss, MAE, экономический результат после издержек, coverage. Сравнить «фильтр входа», «снижение target exposure», «никакого вмешательства» на том же движке. Стратегия не должна отключаться из-за случайной серии. При объединении нескольких агентов учитывать корреляцию дневных PnL, совместные потери и пересечение позиций; капитал распределяет отдельный Portfolio & Risk Agent.

Многократный поиск: [Bailey et al., Probability of Backtest Overfitting](https://escholarship.org/uc/item/4w1110bb), [Bailey & López de Prado, Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551), [Hansen, Superior Predictive Ability test](https://doi.org/10.1198/073500105000000063). PBO/CSCV и SPA — диагностика перебора на общей development history, не замена причинному walk-forward; DSR не применять на 4 днях как доказательство качества. Сравнивать общие дни и учитывать зависимость вариантов. Все эти подходы доступны публично; внутренних алгоритмов лучших фондов мы не знаем и не приписываем им конкретные методики.

## 7. Архитектура будущего модуля (пока только проект)

```text
src/trades_dependencies/
  Road_Map.md
  schema.py          # fill/episode/decision/context contracts, adapters
  accounting.py      # invariants, round-trip conversion, exposure integration
  descriptive.py     # common metrics and tear sheet
  sequence.py        # transitions, streaks, ACF, runs
  inference.py       # block bootstrap, intervals, multiple testing
  excursions.py      # MAE/MFE, markouts, duration
  context.py         # causal join to regimes, time and model forecasts
  visualization.py   # full-day price + trades + exposures; reproducible selection
  reports.py         # compact CSV/JSON/PNG + optional local Parquet
  tests/             # synthetic known dependencies, independent sequences, accounting
```

Эти файлы **не созданы сейчас**. Исследовательские ноутбуки позднее могут использовать модуль из `research/trades_dependencies/`, но реализация общих методов живёт в `src/`. Не делать единую огромную функцию: независимые компоненты, чистые функции, явные параметры, единицы и seeds.

## 8. Критерии готовности

P0 — контракт, accounting, tear sheet и causal join, воспроизводимость существующего аудита. P1 — последовательности, нулевые модели, блоковые интервалы и достаточность выборки. P2 — MAE/MFE и TCA (только когда доступны нужные цены и заявки). P3 — meta-model и совместный анализ агентов, если независимые данные подтвердили эффект. Все стадии требуют тестов с искусственными известными зависимостями и без них, reverse/short, частичными fills, пропусками, одинаковыми timestamps, отсутствием сделок, несколькими стратегиями, timezones и EOD. Данные разделять на development и финальный holdout; ни один вывод о live не следует только из красивой диаграммы.
