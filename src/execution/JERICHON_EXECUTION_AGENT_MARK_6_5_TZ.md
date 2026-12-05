# JERICHON — ТЗ для Execution Agent: Trade Flow Mark 6.5 / 6.6 → live

**Дата:** 2026-12-05. **Статус:** спецификация реализации, не готовый торговый робот.  
**Репозиторий:** `alexandr-kravtsov/quant_finances`, ветка `main`, проверенный commit `d8d9fa54056fee06c2702397704da371a3a67dd8`.  
**Назначение документа:** стартовый контекст для нового чата Execution Agent. В новом чате сначала прочитать этот документ, затем сверить указанные источники с текущим HEAD. Не начинать разработку с нового исследования или переписывания AFML.

## 0. Задача и неизменяемые условия

Перенести наиболее свежую торговую логику исследования Trade Flow в воспроизводимый потоковый модуль, который принимает обезличенные сделки, строит признаки, прогнозирует CatBoost, выбирает целевую позицию и передаёт намерение действующему брокерскому контуру BCS. На первом этапе получить математически эквивалентный replay; затем — paper/shadow на реальных котировках; после отдельного решения владельца — ограниченный live-пилот. Автоторговлю по умолчанию не включать.

- **Не использовать AFML как архитектуру новой стратегии:** нет Dollar Bars, CUSUM, Triple Barrier, 474 признаков, optimal-f, автоматического плеча ×3, старых TP/SL. Это самостоятельная стратегия на raw trades и временных горизонтах. Общая идея причинной обработки данных остаётся.
- Не менять параметры, objective Sortino, исторические результаты, существующие исследовательские ноутбуки, старые production-модели. Не переоптимизировать на Test; не добавлять фильтры по волатильности или стопы внутрь эталонной стратегии. Ограничения брокерского риска — отдельный внешний слой, с явной фиксацией отклонений.
- Не путать сигнал, намерение, заявку, подтверждение приёма, биржевую сделку и завершённый эпизод позиции. У каждого собственный ID и время.
- Не учить/переучивать модель при старте live или warmup. Обучение и Optuna остаются offline. Не выдавать параметры гиперпараметров за веса обученной модели.
- В replay добиться 1:1 с кодом, а не только визуального сходства equity curves. Реальное исполнение не может гарантированно повторить цену следующей обезличенной сделки; это отдельный эксперимент качества исполнения.
- Никаких торговых запросов в рамках подготовки данного ТЗ. Не хранить токены в Git, не публиковать реальные позиции и реквизиты счёта в артефактах.

## 1. Источники и идентификация версии

Сверены непосредственно файлы актуального GitHub, а не ноябрьский ZIP:

| Источник | Роль |
|---|---|
| `research/tradeflow/mark_6/order_flow_mark_6.4.ipynb` | Главный эталон normalization, features, regimes, обучения, прогнозов, отбора политик и отчётов. |
| `research/tradeflow/mark_6/execution_core_mark_6_4.py` | Главный эталон prepare, active_average, engine, simulate, daily_metrics, self_test. |
| `research/tradeflow/mark_6/outputs/mark_6_4/{GAZP,SMLT,YDEX}/{manifest.json,metrics.csv}` | Реальные параметры выбранных trial и отчётные результаты. |
| `research/tradeflow/mark_6/README.md` | История 6.2–6.4; частично устарел относительно notebook и CSV. Не использовать как норматив параметров. |
| `research/execution/mark_3/` | Исторический предшественник правил, не источник новых сигналов. |
| `research/volatility/mark_1/JERICHON_VOLATILITY_MARK_1_REPORT.md` | Ограничения volatility gate и предыдущей AFML-экономики. |
| `live/{live_pipeline,live_engine,bcs_client,bcs_executor,bcs_models,bcs_reconciliation,bcs_websocket,execution_state,trading_controller}.py` | Существующий live-контур. |
| `src/data/providers/algopack_provider.py`, `models/registry.py` | Текущие поставщик market data и реестр старых моделей. |

**Критическое уточнение версий.** Отдельного `order_flow_mark_6.5.ipynb` в просмотренном дереве нет. Файл `order_flow_mark_6.4.ipynb` описывает правила Mark 6.5, но фактический `config.version='mark66_v1'`; docstring ядра — Mark 6.6. Это не три независимо подтверждённые версии. Зафиксировать точный commit, SHA256 notebook/core и run_id конкретного артефакта, а не угадывать по имени. Если в новом чате есть более свежий локальный Mark 6.5/6.6, сравнить diff до переноса. Приоритет: код + manifest конкретного запуска, затем отчёты, затем markdown комментарии. В README/markdown ноутбука есть устаревшие числа trials.

## 2. Что действительно показали исследования

Результаты `best`, 6 bps round trip, MAX_ENTRY_WAIT=5, капитал каждого периода 1 млн RUB, из `metrics.csv`:

| Тикер | Train (in-sample) | Validation A+B | Test | Test drawdown | A/B, наблюдаемые дни | Test, дни |
|---|---:|---:|---:|---:|---:|---:|
| GAZP | +41.55% | +15.17% | −1.63% | −7.56% | 4 / 4 | 8 |
| SMLT | +243.34% | +10.61% | −11.47% | −18.62% | 4 / 4 | 8 |
| YDEX | +141.12% | +6.30% | −5.85% | −7.70% | 6 / 6 | 12 |

Все три Test отрицательны. Validation использовалась для выбора политики/масштаба, Train — для обучения; ни то ни другое не является независимым подтверждением доходности. `fresh_test_start=null`, `test_is_independent=False`. Последний Test заканчивается 2026-12-01. Много trials при коротком Validation B — существенный selection risk. GAZP/SMLT Validation B без отрицательных дней; высокая regularized objective/CAGR не означает прогноз будущего. Новые нетронутые дни сохранять для forward/shadow; не менять Sortino по результатам текущей истории. В предыдущем обсуждении аудит знака short PnL и дневного accounting прошёл, но это не аудит исполнения через брокера.

Volatility Agent mark_1 — отдельная AFML/Dollar Bars ветка на YDEX. По отчёту no_filter −83.54%, gate Q75 −4.50%; все варианты отрицательны, Q75 сократил оборот, но не сделал expectancy положительным. CatBoost лучше по части ошибок масштаба, хуже EWMA по Spearman (0.3343 против 0.4998). Не переносить этот gate в первую live-версию. Не путать 9-й trade-flow признак `vol` с отдельным прогнозом sigma на 50 Dollar Bars. Позднее volatility agent может быть отдельным кандидатом на проверку risk overlay, только после нового исследования.

### 2.1. Замороженные конфигурации для воспроизведения, не разрешение на сделки

Все данные ниже из manifest, с полной точностью, не из округлённых CSV. Не выбирать тикер для реальных сделок по этой таблице.

| Поле | GAZP | SMLT | YDEX |
|---|---|---|---|
| run_id | be7d09c65d8483e5 | d5e794dfb57b9ddd | b531d8b5912d1eeb |
| selected_trial | 234 | 470 | 172 |
| trial_budget | 300 | 500 | 250 |
| window, сделки | 685 | 1265 | 1625 |
| h, секунды | 140 | 165 | 1115 |
| mode | utility | utility | reverse |
| scale | 0.06218794006771108 | 0.1898613208783856 | 0.19991473807088583 |
| policy params | step=.1, band=0, edge=2, risk=.1 | step=.25, band=.1, edge=11.591963257713923, risk=.9196567984785774 | threshold=.8572286647252781 |

Общие: STEP=5 секунд, LABEL_BPS=8, TUNE_COST=6 bps, MAX_ENTRY_WAIT=MAX_EXIT_WAIT=5 секунд, no leverage (target ∈ [−1,+1]), DOWNSIDE_FLOOR=.001, SEED=13, THREADS=4, POLICY_TRIALS=12, MIN_FILLS=20, MIN_DAYS=3. Код текущего notebook: CLF iterations=174, depth=6, learning_rate=.04878345386663297, l2_leaf_reg=2.8327848221755256, MultiClass; REG iterations=150, depth=5, learning_rate=.08, RMSE. Проверить реальные checkpoint/config.json каждого run: текущие настройки не доказывают, что исторические CBM построены именно с ними.

Train / Validation A / B / Test — хронологические дни, приблизительно 60/10/10/20%; точные границы — из coverage.csv и кода `D.period`. Policy и scale (q90 |p_up−p_down|) подбирались на A, window/h на B; обе модели финального trial загружаются без refit. Objective = mean(daily returns) / max(RMS(min(daily returns,0)), .001); годовой Sortino отдельно, sqrt(252), NaN при нулевом downside. Цель не изменять. Список режимов из engine: timed, reverse, close_only, latest, active, utility; flat и long_hold — контроль. В первых трёх bundle используются только utility/reverse, но parity ядро обязано уметь все восемь.

## 3. Целевая архитектура и структура репозитория

Предлагаемая структура (не создавать всё заранее; по одному проверяемому шагу). `src/execution/` — стратегия и вычислительный слой, без HTTP/WS брокера. `live/` — получение online data, orchestration, риск и реальные заявки. Старые `src/backtesting/`, `src/data/`, `models/registry.py` и AFML `live/live_pipeline.py` остаются.

```text
quant_finances/
├── src/
│   ├── data/                       # существующий provider и load_data.py
│   ├── backtesting/                # существующий AFML backtest, не менять
│   └── execution/                  # NEW: детерминированная Mark 6 стратегия
│       ├── __init__.py
│       ├── contracts.py            # Trade, Decision, Forecast, TargetIntent
│       ├── trade_stream.py         # нормализация, dedup, timestamp-группы
│       ├── features.py             # окна сделок, stateful/batch эталон
│       ├── regimes.py              # 5 сессий, EWMA, clustering transform
│       ├── model_bundle.py         # экспорт/валидация/загрузка bundle
│       ├── inference.py            # матрица + CatBoost inference
│       ├── policy.py               # pure transition, intended exposure
│       ├── strategy.py             # оркестрация state + forecast + target
│       └── replay.py               # reference fills + аудит parity
├── live/
│   ├── live_pipeline.py            # прежний AFML: сохранить
│   ├── live_engine.py              # прежний движок: сохранить совместимость
│   ├── mark6_engine.py             # NEW: потоковый worker Mark 6, paper/live
│   ├── mark6_risk.py               # NEW: ограничения, торговые сессии, kill
│   ├── mark6_order_manager.py      # NEW: delta orders, fills, reconciliation
│   ├── mark6_store.py              # NEW: persistent journal/state, SQLite
│   ├── bcs_client.py               # переиспользовать + точечные исправления
│   ├── bcs_executor.py             # переиспользовать transport
│   ├── bcs_models.py               # расширять совместимо
│   ├── bcs_websocket.py            # auth + reconnect + reconciliation
│   ├── bcs_reconciliation.py      # фактические qty, orders, fills, limits
│   └── trading_controller.py       # не запускать два движка на одном счёте
├── models/
│   ├── registry.py                 # старый joblib registry
│   └── tradeflow_mark6/            # NEW: локальный model bundle registry
│       └── <TICKER>/<run_id>/      # файлы ниже; большие веса вне Git
├── research/tradeflow/mark_6/      # оригинал и исходные checkpoints
├── tests/
│   └── execution_mark6/           # NEW: synthetic + golden + mock broker
└── app/pages/03_Terminal.py        # только monitor/controller, позже
```

Конфигурацию bundle хранить в `models/tradeflow_mark6/<ticker>/<run_id>/manifest.json`; операционный конфиг с лимитами и разрешёнными инструментами отдельно, например `live/mark6_config.json` без секретов, локальный runtime state/journal под существующей data-директорией (путь согласовать, например `data/live_state/mark6/`, gitignored). Не плодить `scripts/`, `src/jerichon/` и копии providers. CLI через `python -m src.execution.replay`, `python -m src.execution.model_bundle ...` и `python -m live.mark6_engine ...` (предлагаемые, пока не существуют). Production зависимости не должны импортировать из исследовательских notebooks. `execution_core_mark_6_4.py` остаётся эталоном теста и не модифицируется; переносить функции с доказательством равенства, а не два независимых расходящихся алгоритма.

## 4. Model bundle: главный блокер перед live

### 4.1. Что уже сохранено и чего не хватает

Notebook `model_paths` сохраняет `classifier.cbm`, `regressor.cbm`, `train.json` в `research/tradeflow/mark_6/outputs/mark_6_4/<TICKER>/checkpoints/<run_id>/w<W>_h<H>/`. `train.json` содержит train_n/prior. `config.json`, raw npz, base.parquet, optuna.sqlite3 и прогнозы `local_forecasts.parquet` также локально создаются notebook. В просмотренном GitHub есть manifests/CSV/figures, но нет ни CBM, ни checkpoints, ни local_forecasts.parquet. Не считать, что на диске пользователя они отсутствуют: сначала проверить. Нельзя восстановить CatBoost только по гиперпараметрам и metrics.csv.

Особенно важно: `sc`, `med`, KMeans, DBSCAN/NN и точный порядок K_VALUES/DB_VALUES нужны для inference. В notebook они fit в ветке `else` при отсутствии `base.parquet`; при загрузке cache сохранён только D с cluster IDs, а обученные scaler/cluster objects не экспортированы. Поэтому наличия двух CBM недостаточно. Переобучение preprocessing на всех данных или текущем дне изменит feature vector и нарушит parity.

### 4.2. Состав immutable bundle

```text
models/tradeflow_mark6/GAZP/be7d09c65d8483e5/
    manifest.json        # run_id, ticker, selected trial, code/config hashes
    classifier.cbm       # оригинальные веса trial
    regressor.cbm        # оригинальные веса trial
    train.json           # оригинал
    feature_schema.json  # ordered names, float32, classes, NaN contract
    regime_transform.npz # median, scaler mean/scale, KMeans centers,
                         # DBSCAN components, core labels, eps, IDs
    provenance.json      # train boundaries, data hashes, versions, seeds
    golden_samples.npz   # few vectors + expected probabilities/mu/labels
```

Можно сохранить sklearn объекты в joblib (только доверенные локальные файлы и pinned versions); предпочтительно явные числовые параметры + проверка tie behavior против sklearn, не произвольное pickle из интернета. Все массивы/списки и их порядок проверять по хешам; число features должно совпадать у обоих CBM; clf.classes_=[0,1,2]. `manifest` также включает window, h, policy mode/params/scale, cost, step, LABEL_BPS, entry/exit wait, timezone, правила day reset, источники данных, формат и hash preprocessing, version Python/numpy/pandas/sklearn/CatBoost/numba, code commit, train/validation boundaries и дату заморозки. Не подменять выбранный trial на anchor или best_active_trial при selected_trial=null. FLAT — допустимый результат исследования, при отсутствии выбранной активной конфигурации сделки запрещены.

### 4.3. Экспорт без переобучения CatBoost

1. Найти нужный `run_id`, локальные `config.json`, `base.parquet`, два CBM и `train.json`. Сверить ticker/window/h/trial/seed, SHA256 core, model outputs. Не запускать новый Optuna.
2. Восстановить preprocessing *только* на исходном Train, с тем же D, отсортированным по ticker,ts, теми же cluster_cols, median/fill, StandardScaler и RNG seed. Точная последовательность float32 и sampling из §6. Если исходный fit сохранён в памяти/артефактах — экспортировать непосредственно его. Если нет, реконструировать из cached D по frozen train mask и версии библиотек. `base.parquet` уже содержит признаки EWMA и cluster assignments; сравнить восстановленные assignments по всем строкам с cache. Если отличаются — не выпускать bundle.
3. Проверить матрицу, p_down/p_flat/p_up, mu_bps на сохранённых local_forecasts или повторном **predict-only** выбранного trial на идентичной истории; сравнить отчёт с CSV и exact manifest. При несовпадении выяснить исходную версию/данные, не подгонять. CSV округлены до 7 значащих цифр; использовать исходные полные значения и допуск только для отчётного CSV.
4. Если нет исходных CBM/cache/истории для точного восстановления — зафиксировать невозможность 1:1; новый fit является новым экспериментом с новым run_id, не «восстановленной» моделью. До нового frozen forward evaluation не активировать.
5. Export atomic: временная директория → проверка schema/hashes/golden predictions → rename. Запрещены auto-activate при сохранении, overwrite активного bundle, hot swap с открытой позицией. Реестр Mark6 отделить от старого `models/registry.py`, который сохраняет один .pkl и автоматически делает первую модель ACTIVE. Выбор bundle явный, совместимый с PAPER/LIVE mode и allowlist. Один bundle на ticker на процесс.

## 5. Raw trade stream — точный вход

### 5.1. Канонический контракт

Вход исследования — `data/realtime/<ticker>/<date>/trades.parquet`, не старое `data/for_ml/storage/history` и не Super Candles. Провайдер `AlgoPackProvider.fetch_trades` / `fetch_recent_trades` — кандидат переиспользования. Первым тестом сравнить его выдачу с исходным Parquet (`ts,price,quantity,buysell,tradeno`), включая timestamp precision, sign, quantity units. BCS обезличенные сделки можно использовать только после доказательства одинаковых полей/семантики агрессора и достаточной полноты; иначе сохранить MOEX AlgoPack как источник сигнала, BCS только как execution/quotes.

`normalize` из ячейки 2:
- lowercase column names; обязательны перечисленные 5 полей. `ts` naive интерпретировать в Europe/Moscow (ambiguous/nonexistent → NaT); aware → UTC. Хранить `t` int64 nanoseconds, `day` по MSK, а не UTC или названию папки. Никакого округления ts до секунд/миллисекунд.
- `s`: B/1/1.0 → +1; S/−1/−1.0 → −1. Проверить реальный адаптер: не путать BCS side=2 SELL с MOEX buysell. Цена и quantity numeric, конечные и >0; invalid rows reject с причиной. ID int64, не float (потеря точности). При строковом ID проверять целочисленность и диапазон.
- сортировка `(t,tradeno)` stable; объединение файлов разных дат по фактическому MSK day; dedup по tradeno внутри дня/тикера. Повтор exact same ID/полей пропустить; конфликт одинакового ID с разными t/p/q/s — ошибка и остановка данного тикера. Разные ID при одинаковом timestamp ВСЕ сохраняются. Нельзя `drop_duplicates('ts')`, нельзя отбрасывать `ts<=last_ts` без ID. ID сделки и BCS trade ID — разные пространства.
- Схема Trade: ticker, day_msk, ts_ns, tradeno, price, quantity, aggressor_sign, received_at_utc, source. Для audit сохранять raw + normalization counters.

### 5.2. Целостность доставки

Существующий `LiveEngine` получает хвост 10 000 сделок каждые ~2s; это не гарантия полноты. Выяснить pagination, ordering, cursor и ограничения AlgoPack. Если непрерывный cursor доступен — применять его, иначе overlap и backfill до подтверждённого watermark. Нельзя молча пропускать часть хвоста при всплеске активности, outage, рестарте. Не считать числовой разрыв TRADENO обязательным пропуском (межрыночная нумерация может иметь gaps); использовать подтверждённый cursor/source completeness. Ограничить память (bounded rolling buffers + durable ID/index/watermark), но сохранять достаточную историю для persistence и recovery. При неизвестной полноте, conflicting duplicate, out-of-order за закрытым watermark — freeze новых заявок, mark degraded, восстановить историю и state. Не отправлять задним числом сигналы после catch-up.

### 5.3. Событие решения каждые 5 секунд — не обычная timer candle

`make_session`:

```python
buckets = t // (STEP * 1_000_000_000)
first = np.r_[True, buckets[1:] != buckets[:-1]]
dt = t[first]
ix = np.searchsorted(t, dt, side='right') - 1
```

`dt` — timestamp **первой сделки непустого пятиисекундного bucket**, не граница bucket и не последняя сделка в нём. Для признаков берутся все сделки с тем же timestamp, включая последнюю по tradeno (`ix`). Если bucket пуст — нет события. Нельзя предсказывать на каждом тике, в конце каждого bucket или на фиксированных wall-clock метках.

Live не знает, что пришла последняя сделка с данным ts. Собирается группа timestamp; закрытие группы требует watermark/следующего более позднего timestamp или подтверждения полноты источником. Лишь после этого вычислять признаки. Если следующий timestamp уже наблюдался для закрытия предыдущей группы, цена первой сделки нового timestamp **не доступна как гарантированная цена своего fill**; replay использует её как эталонный proxy, live логирует фактическую latency. Не включать сделки с t>dt в признаки для dt, даже если получены в одном HTTP batch. Обрабатывать все исторические группы в batch последовательно, но устаревшие intent отправлять запрещено; логировать пропуски и разницу с replay. Вести ts_exchange, ts_group_finalized, ts_received, ts_predict_done, ts_intent, ts_submit, ts_ack, ts_fill. Синхронизировать часы; монотонные часы для elapsed durations.

## 6. Признаки и режимы — воспроизвести без приближений

### 6.1. Девять признаков окна W сделок

Вычисления по всем raw trades текущего MSK day, не по ряду решений. `p` цена, `q` quantity, `s` ±1, `t` int64 ns. W выбран из manifest. Сохранять отдельные окна 25 и W. Начальные значения, min_periods, log и ddof должны совпадать с pandas исходника. Формулы для позиции i после завершения timestamp группы:

| Имя | Точная логика `window_features` |
|---|---|
| tfi | rolling_sum(q*s,W)/rolling_sum(q,W) |
| count | rolling_mean(s,W), не количество сделок |
| move | 10^4 * log(p_i / p_(i-W+1)) |
| activity | (W−1)/((t_i−t_(i-W+1))/1e9); span<=0 → NaN |
| impact | sign(tfi)*move |
| delta | tfi_i − tfi_(i-W), нужен ряд TFI или минимум ~2W сделок |
| persistence | длина непрерывной серии sign(tfi) на raw-trade индексе; NaN если sign не finite, ноль — отдельный sign; серия может быть длиннее W |
| concentration | rolling_max(q,W)/rolling_sum(q,W) |
| vol | 10^4*rolling_std(diff(log(p)),W), pandas ddof=1, W доходностей → W+1 цен |

Rolling min_periods=W; заменить ±inf на NaN; итог окна float32, не округлять заранее. `W=25` — base regime input; если W=25 использовать именно base features; для W>25 возможно раннее решение с NaN в части dynamic features. CatBoost получает их согласно исходнику; нельзя глобально dropna, заменять NaN нулём или ждать полного W, если это меняет decision universe. Сперва reference batch-реализация; оптимизация O(1)/deque позже, после побитового/численного сравнения с pandas. Для persistence недостаточно последнего W-буфера: хранить состояние run_length/direction от начала дня. `window_features` выдаёт исходный порядок FEATURES, но matrix переставляет его (§6.4).

### 6.2. Base regime: история только предыдущих пяти пригодных дней

`make_session` пропускает день с <25 сделками. `ref_today=z[['tfi_25','activity_25','move_25']].dropna()`. Если пусто — день пропустить. Первый пригодный день только пополняет history, без D/прогнозов. История — **последние пять пригодных reference sessions**, не последние 5 календарных дат. Для текущего дня thresholds на concatenation history, без сегодняшних наблюдений, не среднее дневных медиан:

- pc = median(abs(tfi_25)); ac = median(activity_25); hi = quantile(abs(tfi_25),.8); lo = quantile(abs(move_25),.3).
- z dropna только по tfi_25/activity_25/move_25; `regime=2*(abs(tfi_25)>=pc)+(activity_25>=ac)` → 0..3.
- absorption = abs(tfi_25)>=hi AND abs(move_25)<=lo; initiative = +1 если impact_25>lo, −1 если <−lo, иначе 0; direction=sign(tfi_25); episode = absorption AND NOT previous absorption (shift fill=False). Сохранять даже если не все используются в matrix, для диагностики.
- share0..share3 — one-hot regime; switch=regime.ne(regime.shift()) (первый True); abs_tfi=abs(tfi_25), log_activity=log1p(activity_25), absorption_rate=absorption float32.
- EWMA для share0,1,2,3, switch, tfi_25, abs_tfi, log_activity, impact_25, absorption_rate, persistence_25. `ewm(halflife=pd.Timedelta(seconds=60), times=z.ts, adjust=True).mean().astype('float32')`, на ряду допустимых base решений внутри одного дня. EWMA стартует заново ежедневно. Не использовать alpha фиксированного периода при нерегулярных ts; не заменять на adjust=False. Для online recurrence учесть elapsed time и pandas NaN semantics; тестировать относительно batch. smooth60 = argmax share0..3 EWMA; не добавлять smooth60 в model input.
- После завершения дня добавить `ref_today` и обрезать history до пяти. Внутри дня thresholds заморожены. Неполные данные не использовать как полноценную сессию без явной маркировки. При новом старте требуется достаточная предыдущая история и текущий день до watermark, а не последний 10k tail.

### 6.3. Frozen clustering transform

`cluster_cols` строго:

```python
['share0_e60','share1_e60','share2_e60','switch_e60',
 'tfi_25_e60','abs_tfi_e60','log_activity_e60','impact_25_e60',
 'absorption_rate_e60','persistence_25_e60']
```

На этапе обучения: X replace inf→NaN; train med=X[train].median().fillna(0); X.fillna(med); StandardScaler.fit(X[train]); A=sc.transform(X).astype(float32). `tr=A[train]`, `rng=np.random.default_rng(13)`, sample=tr[rng.choice(len(tr),min(3000,len(tr)),replace=False)]. KMeans(n_clusters=5,n_init=5,random_state=13).fit(sample); predict A → int16. DBSCAN(eps=1.5,min_samples=20).fit(sample), out-of-sample nearest neighbor из `db.components_`; если dist<=eps → `db.labels_[db.core_sample_indices_[ix]]`, иначе −1; если нет cores → −1. Не делать DBSCAN.fit_predict на live batch. Сохранять core order/labels и tie handling. `K_VALUES=sorted(unique train kmeans)`, `DB_VALUES=sorted(set(unique train dbscan)|{-1})`. Не предполагать 5 DBSCAN-классов, не считать ID числом величины режима.

В live использовать сохранённые med/sc/km/db исключительно transform/predict. Rolling thresholds предыдущих 5 дней обновляются причинно; scaler и кластеры **нет**, до выпуска новой версии модели.

### 6.4. Feature schema и прогноз

Вход обеих моделей: `np.ascontiguousarray(..., dtype=np.float32)` одной строки или batch. Порядок:

1. `move, vol, tfi, count, activity, impact, delta, persistence, concentration` из окна W.
2. 10 EWMA `cluster_cols` из §6.3 **как исходные значения**, не стандартизированные A. Стандартизированные используются только для присвоения кластера.
3. one-hot `[kmeans==k for k in K_VALUES]`, затем `[dbscan==k for k in DB_VALUES]` в сохранённом порядке. Не добавлять ticker ID, future return, h, timestamp или текущую цену как extra feature.

Размер = 19 + len(K_VALUES) + len(DB_VALUES). Проверить feature_count и schema hash у обеих моделей. CatBoostClassifier predict_proba → [p_down,p_flat,p_up] (classes 0,1,2), CatBoostRegressor.predict → `mu_bps`. `signal=p_up-p_down`. Проверить finite probs и mu, сумму probs≈1. Сохранить forecast до расчёта policy: event ID, ticker/day, dt, model run_id/hash, feature schema hash, p_down, p_flat,p_up, mu_bps, window,h, regime, cluster IDs, readiness и latency. Не преобразовывать p_up>=.5 в LONG: это старый другой эксперимент.

### 6.5. Разметка — только offline

`entry_data`: e=searchsorted(t,dt,side='right') (первая строго последующая сделка), valid если существует и wait<=5s. `labels`: target=entry_ts+h, j=searchsorted(t,target,side='left'), valid j>e и выход не более 5s после target; тот же MSK day. Return bps=1e4*(p_j/p_e−1). Классы 0 если r<=−8 bps; 2 если r>=+8; иначе 1. Только finite r для fit, все forecast events для inference/prepare, даже без labels. Никаких label/r/end_ns/last_price/session_end/будущих entry_price в inference. Horizon h — параметр обученного прогноза; **для reverse и utility не означает обязательный выход по h**. Ни label future return, ни label coverage не являются live-фильтром.

## 7. Execution policy: точная state machine эталона

### 7.1. Два разных контракта исполнения

**REPLAY:** `prepare(z,max_wait=5)` сортирует day/ts, фильтрует `wait>0 && wait<=5 && entry_ts<session_end`, finite positive entry_price и last_price. Если несколько сигналов привязаны к одной следующей сделке (`day,entry_ts`), выбрать последний ts. Время строго возрастает внутри дня. Это retrospective eligibility по факту наличия proxy execution, не фильтр по будущей доходности. `session_end` в исходнике = timestamp последней сделки календарного дня; он неизвестен в live. В replay сохранить эту семантику, включая исключение `entry_ts==session_end`. `starts` разделяет дни, `last[k]` — последняя цена исходного дня. `active_average` в эталоне вычисляется после prepare на eligible signals, а не на всех прогнозах.

**LIVE:** нет знания будущего trade/last_price/session_end. Хранить последнюю актуальную decision, проверять freshness, подтверждение timestamp-группы, открытость сессии, качество данных; исполнять только разрешённую актуальную цель по фактическим market data и broker state. MAX_ENTRY_WAIT=5s — именно условие исторического proxy, не обещание, что брокер исполнит за 5s. Отдельно определить max_signal_age, order timeout, slippage limits, cancel/reconcile; не автоматически считать просроченную заявку отменённой. Записывать `reference_target`, `live_target`, блокирующую причину и difference vs reference. Shadow replay на тех же данных ведётся независимо от real ledger. Не воспроизводить пачку старых intents по ценам прошлого, не ждать следующего тика, а затем утверждать, что купили по нему.

### 7.2. State ядра и переходы

На начало каждого дня qty=0, intended=0, expiry=−1, prev=first eligible entry price; equity переносится между днями в рамках одного периода, а при отдельном отчёте стартует с 1e6. Для текущей eligible execution point сначала переоценка: `pnl=qty*(p-prev)`, `equity+=pnl`, `prev=p`. `qty` signed: short отрицательный; short 100→101 при qty=−1 даёт −1, 100→99 +1. Если equity<=0 или nonfinite — invalid, halt. Далее actual weight `w=qty*p/equity`, normalized `s=score/scale`, scale floored at 1e−9. side=sign(s). `target=intended` по умолчанию. Не путать `w` и `intended` — drift допускается. Сравнение для ребалансировки в engine идёт с intended, не с w.

| mode | Точный переход target |
|---|---|
| timed | Если qty≠0 и et>=expiry → 0. `elif` qty==0 и abs(s)>=threshold → sign(s), expiry=et+h. В этот же execution point после expiry не открывать новую позицию. |
| reverse | Если abs(s)>=threshold → sign(s), иначе сохранить intended. Не закрывать автоматически в нейтральной зоне или через h. |
| close_only | Если abs(s)>=threshold: если flat → sign(s); если qty*side<0 → 0; иначе hold. |
| latest | desired=0 если abs(s)<threshold, иначе clip(s,−1,+1). target=clip(round(desired/step)*step,−1,+1). Если abs(target−intended)<band, hold. |
| active | Как latest, но score — active_average. |
| utility | Формула ниже; использует `mu_bps`, не threshold p_up. |
| flat | target=0. |
| long_hold | target=1. |

`active_average`: для текущего eligible signal_i, только eligible сигналы того же дня с `0<=ts_i−ts_j<h`, веса exp(−(ts_i−ts_j)/tau), tau=max(1,h*decay). Текущий вес=1. Удалять сигналы при age>=h. Важно, что окно измеряется signal ts, не fill ts. Тестировать recurrence против оригинального Numba с погрешностью. Для live заранее задокументировать момент eligibility; не подменять replay eligibility неизвестным будущим.

### 7.3. Utility — основной режим GAZP и SMLT

```python
best = w * mu_bps - risk * w * w
target = intended
for j in range(int(round(2 / step)) + 1):
    cand = -1. + j * step
    if abs(cand - w) < band:
        continue
    value = cand * mu_bps - (cost / 2. + edge) * abs(cand - w) - risk * cand * cand
    if value > best + 1e-12:
        best, target = value, cand
```

cost в bps за round trip; edge также bps; risk — коэффициент штрафа за квадрат веса. Сетка перечисляется от −1 к +1; strict comparison/tie behavior сохранять. Точка без изменения actual qty — baseline `w*mu−risk*w²`; при отсутствии лучшего кандидата возвращается intended. Не заменить на `sign(mu)`, на `p_up` или на argmax только среди сетки без baseline. `scale` в этом режиме сохраняется в manifest, но на utility ranking не влияет. Не пересчитывать scale на текущем рынке: для reverse/latest/etc это замороженный validation-A q90.

### 7.4. Quantity, turnover, комиссии, episodes

Если `abs(target-intended)>1e-12`: `new=target*equity/p`, delta=new−qty, notional=abs(delta*p). Если notional>1e−7, fee=notional*(cost/20000), equity−=fee, turnover+=notional, fills+=1, qty=new, intended=target. Сначала размер из equity **до fee**, потом списание fee. При неизменном intended не делать ребалансировку из-за дрейфа actual weight. В replay fractional shares, no lot rounding, leverage target max 1, но actual weight может дрейфовать выше 1. Не заменять на старый AFML optimal-f. Round trip 6 bps означает 3 bps на сторону, а не 6 bps на сторону. При reversal +1→−1 delta ≈ −2 notional, комиссия за обе части, в reference один fill/action. Для episode accounting: на закрытии/развороте net=before−close_fee−opened_equity; закрывающая комиссия abs(old*p)*fee_rate; opening basis нового эпизода при reversal = before−close_fee. Частичные изменения без смены знака не закрывают episode. Не считать каждый rebalance новой независимой сделкой. Отчёт: fills, episodes, turnover RUB/1e6 (в core), gross PnL, fees, expectancy, PF, drawdown, equity. Identity `final_equity=1e6+gross−fees`. Day returns compounded должны давать total_return. В observed days без eligible events добавляется нулевая доходность; отсутствующие raw days не имитировать.

Дневной close в эталоне по последней сделке: mark-to-market от prev к last[k], закрыть всю qty, начислить fee, завершить episode. Peak/DD обновляется на eligible points и day close, не по всем ticks. Для live PnL от actual fills, комиссии и mark-to-market по доступным котировкам; хранить отдельно synthetic reference accounting и actual broker accounting. Никакой искусственной цены `last_price` в реальном ledger.

### 7.5. Различия дня/сессии и закрытие в 23:00 MSK

Обсуждалось принудительное закрытие в 23:00 MSK, но актуальный код Mark6 закрывает по последней сделке MSK calendar day, не строго в 23:00. Прежний `LiveStrategy` содержит проверку 23:00 по входящему trade; это не гарантия закрытия при отсутствии сделок/остановке рынка. В live внешний risk/session manager должен использовать актуальные торговые расписания и статусы по инструменту, с обязательным cutoff не позднее согласованного времени и фактического завершения доступной торговой сессии. Зафиксировать правило владельцем: время запрета новых позиций, время начала flatten, крайний срок, действия если биржа закрылась или осталась частичная позиция. Таймер должен работать без тиков. Не брать `last_price` будущего; не обещать fill после закрытия рынка. Позиции overnight не планируются; если принудительное закрытие не удалось — critical alert, halt на следующие входы, reconcile до разрешения. Это явное operational отличие от эталона; протестировать отдельно, не переписывать исходный backtest и не выдавать его результаты за результаты 23:00 cutoff. Смена даты очищает feature/decision/policy day state, но не удаляет фактические позиции и pending orders из broker ledger.

## 8. Существующий live-контур: аудит и необходимая интеграция

| Файл / факт из текущего кода | Что сделать |
|---|---|
| `live_pipeline.py: LiveStrategy` — dollar bars→CUSUM→features→model→позиция, joblib, барьеры и старый ledger | Не наследовать/подменять этим Mark6. Новая стратегия с другим контрактом и независимым replay. Оставить AFML совместимость. |
| `live_engine.py: LiveEngine` — thread, poll=2s, tail=10000, parallel fetch; lock; `_handle_execution_events` читает закрытые trades и current position | Переиспользовать общую идею worker/controller, но не open/close-driven executor. Нужен per-ticker target-weight/delta manager. Текущий код не покрывает partial resize. |
| `_pending_open_intents`, `_pending_close_intents`, `_executed_intents`, `_pending_client_ids` — in-memory; pending opens отправляются раньше closes | Не воспроизводить в новом движке: риск старых сигналов после включения/разворота, рестарта и двойного открытия. Persistent state, target supersession, reconcile before submit. |
| `BCSExecutor.submit` — market/limit, UUID, paper payload, HTTP success→`submitted` | Сохранить transport, но accepted не fill. Не изменять позицию/капитал по `ok=True`; paper payload без моделирования fills не является полноценным paper. |
| `BCSClient` — refresh exchange, 401 retry, requests.Session, timeout=15, `verify_ssl=False` default | В новом live-контуре TLS verify=True, доверенные сертификаты, редактирование логов, отдельные timeout/retry правила. Не отключать TLS ради прохождения тестов. Token refresh lock, test concurrent refresh/401. |
| `BCSClient.get_order` использует `orderIdType='1'`; executor fallback может вернуть clientOrderId вместо broker ID | Хранить оба IDs отдельно, сверить тип lookup с документацией/реальным read-only response; не смешивать UUID и server ID. |
| `bcs_websocket.py` — bearer из BCS_TRADE_TOKEN, reconnect 5s, callback JSON | BCS_TRADE_TOKEN может быть refresh, а не access. Подключать только актуальный access token, verify WS, heartbeat/subscribe согласно API; при reconnect REST reconciliation. Не считать этот код уже проверенной интеграцией. |
| `BCSReconciler.compare_local_positions` сравнивает только наличие ticker | Сверять account, classCode, signed qty (shares/lots), avg price, active orders, executed qty, fees, незавершённые intents; обрабатывать pagination. |
| `trading_controller.py` — singleton install/start/stop/snapshot | Использовать только один активный engine для счета; не создавать отдельный engine при каждом Streamlit rerun. Статус PAUSED отдельно от flatten/STOP. |
| `models/registry.py` — single .pkl; первая модель auto ACTIVE | Новый bundle registry отдельно, explicit activation. |

Не требуется строить брокерский слой заново: достаточно адаптировать transport и состояние исполнения. Но текущий `live/` не подтверждает, что можно безопасно торговать Mark6 без изменения orchestration. Не исправлять старый AFML код попутно без регрессионных тестов и согласования.

## 9. Broker order manager (BCS) — фактические заявки

### 9.1. Документация, которую сверить при разработке

Официальные страницы: [Quick start / auth](https://trade-api.bcs.ru/), [HTTP](https://trade-api.bcs.ru/http/), [create order](https://trade-api.bcs.ru/http/operations/create/), [get order status](https://trade-api.bcs.ru/http/operations/get-order-by-id/), [orders/cancel/change](https://trade-api.bcs.ru/http/operations/), [trade history](https://trade-api.bcs.ru/http/trades/), [instrument reference + schedule/status](https://trade-api.bcs.ru/http/information/), [WebSocket](https://trade-api.bcs.ru/websocket/), [rate limits](https://trade-api.bcs.ru/restrictions/). Проверены обзорные страницы, создание/статус заявки и ограничения. Детальные JSON schemas/WS status endpoint не полностью доступны через просмотрщик; конкретные единицы и enum ниже требуют сверки с актуальной OpenAPI документацией и broker responses до первого ордера. Не считать поля старого payload нормативными.

Документация указывает refresh token на 90 суток и access token на 24 часа, разрешения read-only или trade/read; token связан со счётом. Заявки POST `/api/v1/orders`, статус GET `/api/v1/orders`. В текущем коде BCS client также использует `/api/v1/orders/search`, `/api/v1/trades/search`. Проверить фактические URL/response schemas, pagination, класс инструмента, размер лота, `orderQuantity` в лотах или бумагах, side/orderType, price step, market order restrictions, short availability, ГО/лимиты, комиссии, session rules. **Критично:** `BCSExecutor._build_payload` сейчас передаёт `orderQuantity=int(order.shares)`. Нельзя предполагать, что это верные единицы API. Проверить на справочнике и документированных примерах до live, unit tests на lot_size≠1. Rate limiter per service/account, не превышать документированные 10 RPS для заявок/статусов/портфеля/сделок/справочника и 200000 order calls/day; 429 → backoff/jitter. WS соблюдать лимиты подписок/соединений, поддерживать heartbeat. Не слепо повторять POST после timeout.

### 9.2. Position targeting и sizing (real execution adapter)

Стратегия отдаёт **целевую экспозицию**; не отправляет HTTP. В replay equity условного субпортфеля, дробные qty. Live equity = явно выделенный budget стратегии, подтверждённый cash/margin/позициями брокера; не умножать доступное плечо на весь счёт и не считать по 1 млн из симулятора. При нескольких тикерах нельзя каждому выделить 100% общего счета. Требовать budgets/aggregate exposure limits; целевой объём в signed shares округлять к допустимому целому лоту (правило rounding toward zero предлагается для безопасного ограничения, а не часть эталона), с проверкой min notional, liquidity, cash, short permission, trading status. `delta_lots=target_lots−confirmed_lots−signed_remaining_open_lots` только при согласованном broker snapshot; неизвестные active orders → freeze. Не накапливать заявки на каждый прогноз. Сохранять intended target при отсутствии нового изменения policy (эталон не делает continuous rebalance). При partial/reject/timeout отмечать pending target и остаток; не считать intended=executed. Перед каждым новым target учитывать ранее выставленные и ещё активные orders. Для reversal безопасное правило пилота: закрыть текущий знак, дождаться подтверждённого fill/flat, затем открыть противоположный знак, если target всё ещё свежий и риск разрешает. В replay разворот — один delta и одно событие, real multi-leg отличается по latency/fees, логировать это. Любая иная политика order execution должна явно согласовываться и тестироваться; не добавлять риск-плечо или auto-short обходом ограничения.

### 9.3. Durable state machine

Предлагаемые внутренние состояния (не BCS enum): `CREATED → SUBMITTING → ACKNOWLEDGED → PARTIAL → FILLED`, либо `REJECTED`, `CANCEL_PENDING → CANCELLED`, `UNKNOWN` при неоднозначном сетевом результате. Каждое решение получает deterministic event_id=(ticker,day,ts_ns,model_run_id); target_intent_id дополнительно sequence/revision, legs — отдельный ID. UUID `clientOrderId` создаётся один раз на конкретную логическую заявку, сохраняется **до** отправки в SQLite WAL. Сохранить broker_order_id отдельно. Transactional outbox: после crash между submit и ack запросить broker status/trades по сохранённому ID, не создать новый UUID и новую заявку. Документация/серверная поддержка идемпотентности должна быть подтверждена; UUID сам по себе не доказывает dedup на стороне BCS. Если ambiguous — UNKNOWN, halt новых заявок по инструменту, reconcile, alert. Retry только после достоверного установления отсутствия исполнения или documented idempotency; использовать тот же ID/payload. Не ретраить stale signals. Новая цель supersedes предыдущую неподанную; поданные/частичные сначала reconcile/cancel остаток согласно broker state. Защитить от двойных WS deliveries по broker trade_id + order ID/account. `submitted`≠`filled`.

### 9.4. Portfolio/risk/reconciliation

Источником истины для реального количества, денежных лимитов и fills является брокер. При старте получить snapshot positions, active orders, executions, available cash/margin, instrument reference; сравнить с local durable store. Unknown/manual position, manual order или несогласованный qty → quarantine, не закрывать чужую позицию автоматически. Для выделенного счёта/субпортфеля явно определить ownership. На каждый fill пересчитать remaining qty, average price, real cash/fees, position; ledger идемпотентен. Периодическое REST reconciliation + после WS reconnect, 401, timeout, restart, reject и перед session flatten. Несогласованность → disable new risk, уведомить владельца. Отдельно контролировать session clock и freshness market stream: kill-switch на stale quotes/data gaps, broker disconnect, unknown orders, duplicate engine, нарушение max risk, неверный model hash.

Не назначать суммы за владельца. Для пилота он должен явно задать max capital allocation, max order notional, max gross exposure, max position/ticker, max daily loss, max drawdown, max orders/minute, max slippage/spread, allowed instruments и разрешение short, session cutoffs. До заполнения и валидации — режим без реальных заявок. При hard-limit breach блокировать новые/увеличивающие risk заявки, позволять только проверенные reduce/flatten действия по выбранной emergency policy. Kill переключатель должен работать без UI; отдельно freeze entries, cancel strategy orders, flatten verified positions, stop process. Нельзя считать stop worker закрытием позиции. Если брокер недоступен — alert и явная инструкция ручного контроля, не объявлять позицию закрытой.

## 10. Warmup / state recovery / UI

**Startup flow:** validate config/bundle → take single-writer lock/account ownership → broker snapshot (в live/read-only; paper без торгового POST) → load previous 5 usable session references → replay current complete history до watermark (market/features only, no orders) → compare computed vs stored state → arm shadow/readiness. Не отправлять сигналы из warmup, stale/backfill or paused interval. При включении автоматизации — ждать нового допустимого decision, не слать накопленный backlog. Состояние `WARMING`, `READY_SHADOW`, `READY_PAPER`, `ARMED_LIVE`, `DEGRADED`, `HALTED`; ARMED требует отдельного осознанного действия владельца, разрешённого bundle и все gates. Default PAPER/disabled. Рестарт после аварии не должен auto-arm live. При intraday restart восстановить raw groups, rolling features, EWMA, active signal history, intended/expiry и last decision, но actual position/qty из broker reconciliation; при невозможности доказать состояние — fail closed. Warmup не изменяет account balance.

**UI:** только после CLI/replay/paper. `03_Terminal.py`/controller отображает source status, ticker/run_id/window/h/mode, current probabilities + mu, shadow target vs actual exposure, pending/unknown orders, fills/fees/PnL, timestamps/lag, last decision, readiness/paused/automated, stop/flatten buttons с ясной семантикой. Streamlit rerun не пересчитывает модель и не создаёт новый broker worker. Не выводить API.env/token/personal account IDs. Существующие вкладки и старый Quant Lab не менять без необходимости.

## 11. Тестирование: критерии приёмки, а не только py_compile

### 11.1. Unit / synthetic

- Сохранить тесты `raw_self_test` и `execution_core.self_test()` и запустить без изменения эталона. Raw: повтор timestamp с разными trade IDs; overlap exact ID; conflicting ID; cross-folder MSK date, aware/naive timestamps, ns/us, invalid buysell/quantity, out-of-order, empty/sparse day. Сравнить сортировку и row counts. Не терять сделки при одинаковом t.
- Decision grid: несколько trades в первой timestamp group, несколько buckets и пустой bucket, crossing MSK day, late delivery, batch size 1/random/10000; одинаковый decision_ts/ix независимо от batching при полном упорядоченном входе. Никакого prediction до закрытия группы.
- Features: W=25/685/1265/1625, короткое окно, span=0, zero sign, delta at 2W, persistence длиннее W, vol ddof=1, NaN and dtype parity, future perturbation. EWMA irregular timestamp/first switch/day reset/5 reference sessions/no history; KMeans/DBSCAN nearest core, tie/no core/unknown class; feature schema order mismatch -> reject.
- Inference: clf classes, both CBM, loaded artifact hashes, predict-only golden vectors, no fit/Optuna in live, NaN propagation matching CatBoost.
- Policy: 8 modes vs engine, target ties, threshold boundary, band strict '<', drift with unchanged intended, timed expiry and same-point no reopen, close_only vs reverse, active horizon expiry, utility baseline/tie and positive/negative mu, fee 3 bps per side, zero-cost long/short, partial resizing, reversal, no fills, invalid equity. Reversal two episodes? Check exact closure count and new open; final episode completed at day end. Check accounting identity, compounded daily returns, drawdown, fill/episode counts.
- Fills: strict next ts, wait exactly 5 and >5, last trade exclusion, multiple decisions to same entry group, nonfinite price, end-of-day. Regression against original prepare/engine, not approximate chart. No future-derived fields in inference; perturb later prices and confirm earlier forecast unchanged.

### 11.2. Golden replay на фактической истории

For each ticker/run: pin source commit/data/bundle; load exact saved raw NPZ or reproduce canonical input, cached D and original forecasts. Offline replay pipeline must match decision counts/order, full raw trade sequence, base features, daily thresholds, EWMA, cluster IDs, feature vector values/NaN masks, p_down/flat/up & mu, eligible rows + entry timestamps/prices, mode/target/delta/fees/fills/episodes/day close, daily equity/metrics. Compare arrays with exact IDs/masks/labels and tight numeric tolerance justified by dtype (e.g. float32 features rtol 1e−6 with appropriate atol, prediction tolerance ~1e−7 subject to actual pinned libraries; no tolerance for decisions, fills and discrete state). Utility tie changes causing different target are failure even if total return similar. Reference `prepare`/`engine` currently returns aggregate/daily not per-decision journal: create an instrumented **separate** trace/reference without changing original file, verify aggregates match first. Store divergence CSV with first mismatched event, not only total return. Full backtest on existing history is reproducibility check, not fresh evidence.

Reproduce `metrics.csv` for cost 6/wait 5 and sensitivity 0/8/12 bps and wait 1/15 (frozen parameters, no retune). Include separate periods with 1m reset, combined validation compounded A+B, dates with no fills. Source CSV has rounding, compare with full precision baseline from local artifact. Report exact run_id and data interval. Stop on missing artifact or mismatch; do not silently substitute models. Record time spent per inference and per event; measure processing latency p50/p95/p99, queue lag, data throughput, CPU/memory, backlog; ensure no lost raw trades and that current signals can be processed inside declared freshness budget under load.

### 11.3. Broker mock / integration

Use fake transport before actual BCS access. Tests: accepted without fill; partial fills and cumulative quantity; repeated/out-of-order WS events; fill before ack; timeout before/after accepted; process restart between persisted intent and response; cancel/fill race; reject/403/429/401/token expiry; disconnect with pending order; mismatched broker position; manual position; lot_size>1; unavailable short; flat, +→− reversal, fractional target rounded; stale target on re-arm; market closed and no trades at cutoff; kill switch; two workers same account; paper does not call trade POST. Verify final signed position and ledger match mock executions. Real API tests initially read-only (auth, reference, quote, portfolio, schedules, statuses, WS connectivity). Avoid tests sending actual orders simply to check endpoint shape. Exact request/response contract and account permissions must be validated before live.

### 11.4. Shadow / paper / limited live promotion gates

Shadow runs on fresh, previously unused market days with frozen bundle. Produce forecasts and both reference proxy/realtime executable estimates; collect BBO, spread, observed latency, slippage assumptions, hypothetical lots/fees; no orders. Distinguish shadow proxy fills and simulated fills (paper) from BCS executions. Test all observable session/reconnect/no-tick conditions. Predeclare evaluation dates/criteria and max risk, don't reselect ticker/trial on fresh results and then call them out-of-sample. Assess net costs under actual commission, spread and latency, activity, drawdown, data integrity, recovery; compare flat benchmark. No live promotion on negative economic evidence or unresolved mismatches. The current three Test results do not meet evidence of positive after-cost expectancy. First experiment can start with shadow/paper while accumulating more history, without changing research objective. Live pilot only after explicit approval and independently reviewed positive forward evidence + operational gates; require small separately approved capital/risk limits, monitoring and manual kill. No unattended real orders as a side effect of running a notebook, export or tests.

## 12. Порядок реализации в новом чате и deliverables

**Этап A (сначала, без BCS trading):**
1. Открыть текущий HEAD и этот ТЗ. Проверить нет ли новой версии notebook/core. Прочитать исходники §1, локальный manifest/checkpoint inventory, показать точный список существующих artifact files. Если отсутствуют CBM/preprocessor — остановить интеграцию реальных сделок, но продолжить разработку/test fixtures и экспорт. Не просить токены в чат.
2. Создать `src/execution/` с contracts/feature pipeline/regime transform и `model_bundle.py`. Минимальный export CLI для exact selected trial, без обучения. Тесты golden schema/prediction. Сначала один ticker для проверки pipeline, не выбирать его в качестве реального вложения; затем прогнать остальные.
3. Реализовать policy + replay, сравнить original core. Сдать только новые/изменённые файлы и тесты, команды запуска и отчёт о фактических проверках. В частности показать первый event и first mismatch, если parity не достигнута.

**Этап B:** online market-data adapter / state recovery / shadow worker. Сохранение сырых данных и journal, realtime feature parity, clock, latency and backfill; shadow no-trade. CLI пример (проектный интерфейс, ещё не реализован): `python -m live.mark6_engine --mode shadow --ticker GAZP --run-id be7d09c65d8483e5`. Для Windows CMD из корня проекта в актуальном venv/conda, без bash-команд. Зависимости сверить с `requirements.txt`; фиксировать версии от checkpoint. Не менять глобальное окружение пользователя без необходимости.

**Этап C:** order manager + paper broker, risk + reconciliation + persistent outbox; mock integration, read-only BCS validation. Существующие transport files расширить точечно, не пересоздавать всю структуру. Запуск paper должен быть возможен без trade token и не делать торговых запросов. UI позднее, после тестов worker.

**Этап D:** только при подтверждённых gates и явном решении владельца — ограниченный live-пилот. Отдельный checklist включения/выключения, журнал fills, broker PnL, сравнение со shadow. Не включать реальные сделки в ходе создания файлов.

### Acceptance checklist

- [ ] Источник/commit/run_id и original artifacts подтверждены; отсутствующие файлы перечислены честно.
- [ ] CBM + frozen regime transform + feature schema проверены на golden samples, без fit в live.
- [ ] Replay равен эталону по событиям, фичам, прогнозам, target decisions, qty/fills/fees/equity, всеми tested modes.
- [ ] Raw feed completeness, timestamp grouping, lag/catch-up/restart подтверждены тестами.
- [ ] Paper/shadow без торговых запросов и без stale-intent replay; fresh forward evaluation задокументирована.
- [ ] BCS schema, quantity units, instrument lot size, shorts, session schedule и actual fees проверены; order state/reconciliation persistent, TLS enabled.
- [ ] User-defined risk budgets, cutoff, kill/flatten, restart/unknown-order logic проверены; автоматизация default OFF.
- [ ] Старые notebooks/AFML/прочие модули не повреждены; архив только изменённых/новых файлов с относительными путями.

## 13. Открытые вопросы, которые нельзя угадывать

1. Где локально сохранены checkpoint dirs для трёх run_id и исходные версии sklearn/CatBoost? Есть ли `base.parquet` и `local_forecasts.parquet`, можно ли точно восстановить frozen cluster transforms? GitHub сам по себе недостаточен.
2. Пользователь называет Mark 6.5; в актуальном commit код 6.6 внутри filename 6.4. Если есть не залитый более свежий вариант, он должен стать новым явно зафиксированным эталоном после diff.
3. Семантика timestamp/quantity/aggressor/tradeno в live provider относительно raw parquet; completeness and actual latency; доступ к полным историческим raw sessions. Не менять research signal timing ради удобства polling.
4. Реальные BCS payload schemas, lot units и account status, order ID types, комиссия/short/margin, расписание и cutoff 23:00; WS детальная schema недоступна полностью в текущем просмотре. Требуется read-only validation, а не пробная заявка без контроля.
5. Выделение капитала, aggregate limits, разрешение short, тип исполнения, entry/flatten cutoff, risk thresholds, monitoring. Не выводить из прошлой AFML настройки ×3; эти вопросы относятся к отдельному live approval, не блокируют replay/shadow.
6. Текущие результаты всех трёх Test отрицательны. Нельзя обещать доходность или переносить Train на реальный счёт. Volatility gate не подключать автоматически.

## 14. Источники и границы проведённого аудита

GitHub: [зафиксированное дерево репозитория](https://github.com/alexandr-kravtsov/quant_finances/tree/d8d9fa54056fee06c2702397704da371a3a67dd8); [notebook](https://github.com/alexandr-kravtsov/quant_finances/blob/d8d9fa54056fee06c2702397704da371a3a67dd8/research/tradeflow/mark_6/order_flow_mark_6.4.ipynb); [execution core](https://github.com/alexandr-kravtsov/quant_finances/blob/d8d9fa54056fee06c2702397704da371a3a67dd8/research/tradeflow/mark_6/execution_core_mark_6_4.py); [results](https://github.com/alexandr-kravtsov/quant_finances/tree/d8d9fa54056fee06c2702397704da371a3a67dd8/research/tradeflow/mark_6/outputs/mark_6_4); [live](https://github.com/alexandr-kravtsov/quant_finances/tree/d8d9fa54056fee06c2702397704da371a3a67dd8/live); [Volatility mark 1 report](https://github.com/alexandr-kravtsov/quant_finances/blob/d8d9fa54056fee06c2702397704da371a3a67dd8/research/volatility/mark_1/JERICHON_VOLATILITY_MARK_1_REPORT.md). Использованы также найденные выдержки из последних обсуждений Order Flow и Volatility; полного экспорта обеих переписок не было. Выводы и параметры проверены по текущим файлам, а не реконструированы из переписки. BCS источники в §9.1.

Это техническое задание, не отчёт о реализованном роботе. В текущем сеансе исходники/метаданные прочитаны, фактическое обучение, runtime replay, брокерская авторизация и торговые запросы не выполнялись. Файлы репозитория не изменялись. Предложенные новые имена модулей, формат bundle, SQLite и порядок promotion — проектные решения для следующего чата, а не существующий код. Финансовая доходность не гарантируется.
