# JERICHON — Volatility Agent Mark 2

## Cost-aware filtering поверх замороженного Order Flow Mark 6.4

**Статус:** готовый исследовательский протокол и код для локального запуска; результаты по реальным данным ещё не получены. Не AFML. Ни один исходный файл Mark 6.4 не изменён. Не предназначено для live.

### 1. Источники и контракт

Изучены `research/volatility/mark_1/` (включая агрегированные результаты), `research/tradeflow/mark_6/README.md`, `order_flow_mark_6.4.ipynb`, `JERICHON_mark_6_audit.ipynb`, `export_mark_6_4.py`, `execution_core_mark_6_4.py` и JSON экспортов `models/mark_6/<ticker>/`. В текущем репозитории Mark 6.4 — бывший Mark 6.6. Это не AFML и не Dollar Bars: окно задано числом прошлых сделок, решения на событиях с шагом 5 секунд, H — секунды после фактически исполнимого входа; цена входа — первая сделка строго после сигнала, ожидание не более 5 секунд. Выход для label — первая сделка не ранее entry+H, ожидание не более 5 секунд, без переноса между московскими днями. Базовые прогнозы `p_down/p_flat/p_up`, `mu_bps` заморожены. Комиссия в движке `cost/20000` на каждый исполненный notional, то есть 6 bps round trip = 3 bps на сторону.

| Тикер | Window, trades | H, seconds | Policy |
|---|---:|---:|---|
| GAZP | 685 | 140 | Utility |
| ROSN | 1765 | 915 | Reverse |
| SMLT | 1265 | 165 | Utility |
| VTBR | 185 | 375 | Reverse |
| YDEX | 1625 | 1115 | Reverse |

Таблица — состояние экспортов на момент чтения GitHub; код читает локальный manifest/strategy JSON, сверяет их, а не хардкодит конфигурацию. Проверяет контрольную сумму compact model, если файл присутствует; не десериализует и не переобучает directional model. `local_forecasts.parquet` хранится локально, в публичном дереве GitHub его нет. Сохраняем идентификатор run, hash прогнозов, hash движка. При несовпадении baseline с исходным движком или опубликованными CSV вычисление останавливается.

В Mark 1 уменьшение активности не улучшало expectancy: YDEX без gate −83.54%, Q75 −4.50% с 58 сделками, но expectancy Q75 отрицательна. В Mark 6.4 изменены семантика сигналов и исполнения. Mark 1 не является контрольной стратегией настоящего исследования. По README Mark 6.4 последний исторический Test у GAZP/SMLT/YDEX отрицательный, несмотря на положительные Validation. Поэтому цель — проверить incremental net edge, а не предполагать, что baseline прибыльный.

### 2. Установка и запуск

Распаковать ZIP **в корень JERICHON**: появятся только `research/volatility/mark_2/`, `src/agents/volatility/`, `tests/test_volatility_mark2.py`. Не распаковывать в `research/volatility/mark_2/` повторно. Использовать текущую среду Mark 6.4 (Python, pandas, numpy, numba, scikit-learn, CatBoost, scipy, matplotlib, pyarrow, joblib; pytest для тестов). Сначала проверить:

```cmd
python -m pytest tests/test_volatility_mark2.py -q
```

Запускать ноутбуки последовательно 01 → 02 → 03. В первой конфигурационной ячейке каждого ноутбука одинаковый список `TICKERS`. По умолчанию пять экспортированных инструментов; при первом smoke run можно выбрать `['YDEX']` или `['GAZP']`. Не выбирать тикеры по результатам Test. Папка результатов — `research/volatility/mark_2/results/<ticker>/<run_id>/`. Не надо менять исходники и импорты существующего проекта. Корень ищется через текущую директорию/родителей, VSCode `__vsc_ipynb_file__`, переменную `JERICHON_PROJECT_ROOT`.

Для каждого тикера обязательны существующие локальные файлы:

- `research/tradeflow/mark_6/outputs/mark_6_4/<ticker>/{manifest.json,metrics.csv,daily_equity.csv,local_forecasts.parquet}`;
- `models/mark_6/<ticker>/<ticker>_strategy.json`;
- точные канонические `outputs/mark_6_4/<ticker>/checkpoints/<run_id>/raw/<ticker>_<day>.npz` для 02 и точных tick MAE/MFE в 01; `base.parquet` в том же checkpoint — для regime, kmeans, dbscan (опционально; если отсутствует, эти поля неизвестны).

Если локальные прогнозы или raw checkpoint удалены, нельзя тихо заменить их новым Optuna-прогоном. Восстановите артефакты **того же run_id**. Если изменились метаданные или цены, проверка остановится. 01 может выполнить аудит по прогнозам без raw, но отметит отсутствие tick MAE/MFE и исторической волатильности; 02 без raw не выполняется. При нескольких тикерах notebook сохраняет список ошибок и успешных тикеров; по умолчанию `CONTINUE_ON_ERROR=False`, чтобы ошибка не замаскировалась. Для длительных прогонов можно включить `True`.

### 3. Разбиение данных и запрет leakage

- Train: модели волатильности/движения обучены на фактических будущих targets, с явной проверкой `target_end < start(Validation A)`. Их признаки содержат только прошлую траекторию и причинные поля режима; базовые Train predictions (in-sample) не используются в обучении этих моделей.
- Validation A: калибровка порогов и обучение H meta-model на **out-of-training** прогнозах замороженной направленной модели. Это один хронологический OOF-подобный блок, не полноценный nested cross-fit: сам выбор масштаба/политики Mark 6.4 уже использовал Validation A/B. Метамодель обучается на baseline proposals с известным к концу блока counterfactual outcome; minimum 30 proposals, по 5 каждого класса. При недостатке данных H явно пропускается, а не обучается на Test или in-sample Train.
- Validation B: подбор порогов/интенсивности под заранее заданные fill retention targets; выбирается ближайшая точка к цели, при равном расстоянии — больше net return, затем фиксированный ID. Все параметры сохраняются до расчёта Test.
- Test: только evaluation замороженных вариантов. Исторический Test Mark 6.4 уже известен и **не является новой независимой выборкой**. Нужна следующая действительно неиспользованная история для подтверждения. Не менять grid после просмотра Test.
- Все raw dates для оценки берутся из оригинального `daily_equity.csv`, включая наблюдаемые дни без исполнений. Нет случайного split, нет искусственного размножения перекрывающихся labels. Forecasting metrics и обучающие labels не требуют исполнения сделки текущей стратегией. Невалидный будущий exit исключается только из оценки/обучения, а не из потока исполнения. Mark 6.4 `prepare()` сохраняет последний известный сигнал перед одной и той же следующей сделкой.

### 4. 01 — Trade Economics

Независимый исследовательский replay с теми же правилами Original Mark 6.4. Сверяем `total_return`, gross, fees, turnover, fills, episodes, expectancy, PF, drawdown и дневную доходность с оригинальным Numba core, затем с опубликованными `metrics.csv`/`daily_equity.csv` при 6 bps. Не доверяем только флагу accounting identity. Baseline начинается с 1 млн ₽ на каждый период. Для совместного Validation сохраняется единая цепочка A+B.

`fills` — отдельные изменения фактического количества позиции. `episodes` — непрерывная позиция одного знака от открытия до полного закрытия/разворота. При reverse одна сделка исполнения, но закрытие старого episode и открытие нового, комиссии распределяются между ними по notional. Внутренние partial add/reduce не создают новый episode. В fill ledger gross realized считается по средневзвешенной базе входа; `net_cash_contribution=realized_gross-fee` — бухгалтерское разложение, не изменение mark-to-market equity на конкретном fill. В episode ledger gross = net + allocated fees. Проверяются суммарные идентичности. Оцениваем cost flip: gross > 0, net <= 0. Длительность и realized outcomes — только анализ.

MAE/MFE: net MTM относительно initial episode equity с учётом уже уплаченных fees, сначала по execution marks, затем по точной canonical tick tape между fills (учтены partial changes и reverse); не включают гипотетическую комиссию за ликвидацию в каждой промежуточной точке. Цена входа соответствует первой сделке после сигнала, day_end — последней сделке. Если raw tape отсутствует, только sampled excursions. Это исследовательская цена сделки, не BBO. Выводятся распределения, группы long/short, duration, confidence, |mu|, regime, past volatility, действия, комиссии, оборот, число cost flips, equity curves.

### 5. 02 — Volatility Forecasting

Единицы: доходность в bps, realized variance в bps². H индивидуален для тикера. Event-time sampling = сумма квадратов лог-доходностей по последовательным raw trades от executable entry до label exit; число сделок случайно и сохраняется только как target diagnostic. Clock-time sampling = сумма квадратов приращений log price на 5-секундной as-of сетке между теми же точными endpoint prices. Это два способа измерить RV на одном экономическом горизонте H секунд, а не перенос произвольного горизонта N баров. Event-time признаки дополнительно используют оптимизированное окно прошлых trades. Будущая дисперсия не используется в фильтре.

Сравниваем causal rolling H RV, EWMA (clock: средний квадрат 5-секундного изменения × H/5; event: средний квадрат tick-return × прошлое число ticks в H), CatBoost log RV и HAR-style log RV с H/5H/20H прошлой историей (внутри сессии, длинные окна могут отсутствовать; train-only imputation). HAR здесь многомасштабный аналог, не классический дневной HAR-RV. Tick RV может быть завышен microstructure bounce. CatBoost предсказывает log variance; exponentiation без bias correction, калибровка проверяется. Отдельно CatBoost absolute terminal return, probability |return| > nominal cost, long/short positive net return при точной round-trip fee на H, квантили terminal return 10/50/90%. Crossing квантилей сохраняется, не скрывается. Все вероятности cost-aware обучаются при 6 bps, не пересчитываются на Test по новому cost. Cost sensitivity меняет actual execution cost и исходную Utility, а не переобучает вероятности.

Метрики: QLIKE (неотрицательная normalized форма), MAE/RMSE log variance, Spearman, MAE абсолютной доходности, Brier/AUC/logloss, pinball loss, quantile coverage, daily losses, calibration. Для сравнения RV используется общий набор валидных timestamps. Train metrics — in-sample. OOS forecasting plots отдельно от торговой экономики. CatBoost clock RV — заранее фиксированный gate input, выбор победителя по Test запрещён. GARCH и Gaussian Processes отложены.

### 6. 03 — Filtering & Position Management

Все варианты используют одни directional probabilities и mu, одну политику, H и scale, те же даты и цену исполнения. Исходная Utility считает `w*mu - risk*w²`, сравнивает с candidate utility и стоимостью изменения позиции. Мы не меняем оригинальный core и не подменяем его сигналами другой модели. Независимый replay нужен для вмешательства в proposed target с сохранением state; parity обязательна.

| Family | Механизм |
|---|---|
| A | Без overlay, точный baseline. |
| B | Допуск risk-increasing proposal при достаточном прогнозе clock RV CatBoost. |
| C | `abs(p_up-p_down)*(1-p_flat)*max(0, sign(target)*mu_bps)`. |
| D | C × прогноз sigma. Единственная заранее заданная комбинация. |
| E | Вероятность положительного standalone terminal net edge для proposed side, при 6 bps; не вероятность net результата всей политики. |
| F | Utility: дополнительный адаптивный safety edge, усиливаемый при малом ожидаемом движении относительно издержек. Исходный `cost/2` присутствует один раз. Reverse: отдельная incremental-mu band `delta_w*mu - cost/2*abs(delta_w)`. |
| G | Уменьшение размера risk-increasing target при высоком sigma относительно медианы Val A, без rebalance только из-за изменения sigma при неизменном proposal. Не увеличивает исходный target. |
| H | Logistic meta-labeler на OOF-подобных baseline proposals Val A. Использует текущую экспозицию, предлагаемый target, delta, p_down/flat/up, mu, волатильность и прогнозы net edge; предсказывает полезность изменения относительно hold. |

Meta target: фиксируем обе альтернативы (target vs current exposure) до одинакового H и ликвидируем, без последующих вмешательств модели. Incremental bps of equity = `(target-w)*r - cost/2*abs(target-w) - cost/2*(abs(target)-abs(w))*(1+r/10000)`. Затраты за изменение сейчас и разница будущего закрытия обеих альтернатив; уже понесённые расходы — sunk. Это приближённая контрфактическая H-horizon задача, не оптимальная политика и не обещание фактического episode PnL. Состояние `w` известно на execution proxy перед fill, а не на предыдущем signal_ts; live потребует исполнимую котировку. Fit только Val A; confusion matrix Val B/Test на baseline proposal cohort, не только на принятых сделках. Динамическая метамодель применяется к текущему состоянию overlay, возможен state distribution shift.

По умолчанию filter действует на entry/increase/reverse, rejected → HOLD; normal reduction/close, timed expiry и day_end не veto. Дополнительная заранее заданная абляция одного выбранного на Val B E/D варианта: entry-only, increase-only, reverse-only hold, blocked reverse → close, blocked reverse → reduce once. Последний вариант сокращает позицию на 50% только при новом противоположном proposal, не каждое событие. В исходном Mark 6.4 нет стопов/TP или отдельного live risk exit, есть timed expiry и закрытие в конце московского календарного дня. **23:00 strict cutoff исходным historical core не реализован**: это отмечено, parity не нарушаем; отчёт 01 показывает fills после 23:00. Никакого нового 23:00 cutoff или плеча 3x здесь не добавлено; исходный target cap ±1, actual exposure может дрейфовать. Это не новая live-система.

### 7. Статистика, отбор и результаты

Retention — отношение числа fills к baseline; отдельно episodes, turnover, active days, raw/eligible signals, proposed changes, rejected, gross/net expectancy (RUB/episode), PF, Sharpe/Sortino, drawdown, daily return distribution. Удержание прибыльных/убыточных baseline episodes определяется по точному совпадению entry timestamp + side; альтернативные exits могут меняться, поэтому это cohort match, не причинное доказательство удаления сделок. Unmatched overlay episodes выделяются. Цели 30/50/70/85/100% подбираются на Validation B; у каждой выводится фактический retention и gap, недостижимые цели не выдаются за достигнутые. Сценарий 0 bps диагностический, не реалистичный. Сравнение при 0/2/4/6/8/12 bps round trip, без повторного списания fees. Incremental return/PnL и saved turnover/fees вычисляются относительно baseline **той же стоимости**. История Test не используется для отбора. Pareto dominance по expectancy, total_return, drawdown (ближе к 0 — лучше), fill retention; нулевые episodes имеют неопределённую expectancy и не попадают в frontier. Все выбранные кандидаты, включая отрицательные, сохраняются; не объявляем универсальный лучший retention. Доверительные интервалы paired moving-block bootstrap по 3 наблюдаемым торговым дням, 1000 повторов при 6 bps для incremental compounded return и разницы expectancy, не bootstrap отдельных перекрывающихся labels. При <20 днях интервалы exploratory, <3 дней не вычисляются. Это не correction for multiple testing. Модели и пороги не дообучаются после Test.

Выходы в `01_economics`, `02_forecasting`, `03_filtering`:
- CSV baseline summary, fill/episode ledgers, действия и разбивки, PNG distributions и equity;
- Parquet прогнозов на всех decision timestamps (включая unresolved labels), CSV метрик и daily losses, joblib исследовательских моделей, volatility/calibration plots, episode volatility diagnostics;
- CSV всех Val B candidates, выбранные retention targets, JSON замороженных overlays и meta coefficients, strategy comparison при всех costs, daily return/equity; fills/episodes CSV для всех фиксированных вариантов при 6 bps; meta confusion matrices, proposal targets, Pareto/retention/equity/distribution PNG.

### 8. Критерий вывода

Отрицательный Test сохраняется. Если overlay лишь сокращает число сделок без улучшения expectancy и без преимущества при достаточной retention, гипотеза не подтверждена. Если результат улучшился, но доверительные интервалы пересекают ноль или мало активных дней, это exploratory evidence. Проверка нового независимого периода, реалистичной bid/ask/latency/lot execution, строгого cutoff, отдельных risk limits обязательна перед любым внедрением. Никакой отбор по окончательному Test. Следующий исследовательский шаг при достаточном объёме данных — полноценное nested cross-fit meta-model и контрфактическая policy-value оценка на последовательностях состояний; GARCH/GP — дополнительный forecast benchmark.

### 9. Проверка сборки и известные ограничения

Синтаксис Python и ноутбуков проверяется при сборке. Синтетические unit tests проверяют long/short, комиссии, reverse, partial accounting, hold/close/reduce, timed exit, causal target alignment, purge, cost labels и block bootstrap. Проверка с оригинальным core выполняется автоматически при запуске в локальном checkout; среда сборки не содержит raw history, local forecasts и оригинальный исходник на диске (GitHub прочитан через connector). Numba compilation в среде сборки не завершилась в лимит времени; Python-mode synthetic tests (`NUMBA_DISABLE_JIT=1`) — 7 passed, 1 skipped (реальный core отсутствует). Это не full integration test. При первом запуске на локальной машине Numba компилирует новый kernel, может потребоваться время. Не выдаём прогнозные/торговые цифры за уже полученные результаты.
