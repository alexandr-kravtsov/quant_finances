# JERICHON — Volatility Agent, исследование mark_1

**Источник:** `research/volatility/mark_1/JERICHON_VOLATILITY_AGENT_01.ipynb` и CSV в `research/volatility/mark_1/results_mark_1/`  
**Инструмент:** YDEX  
**Период OOS:** 9 октября — 17 ноября 2026  
**Режим данных:** Dollar Bars, порог 10 000 000  
**Горизонт прогноза волатильности:** следующие 50 Dollar Bars  
**Walk-forward:** три последовательных OOS-фолда WF1–WF3  
**Статус:** исследовательский результат; не готов к включению в live.

---

## 1. Краткий вывод

Первый эксперимент дал полезный, но отрицательный торговый результат.

1. **Прогноз волатильности CatBoost содержит информацию о будущем масштабе колебаний**, но его преимущество над EWMA/rolling зависит от метрики. CatBoost лучше по MAE/RMSE log-sigma и QLIKE, однако заметно хуже ранжирует наблюдения по будущей волатильности (Spearman).
2. **Volatility gate резко сокращает число сделок и просадку**, особенно на Q75. Но он не сделал торговую стратегию прибыльной: все четыре варианта имеют отрицательный compounded total_return и profit factor ниже 1.
3. **Главная обнаруженная проблема — экономика сделки и издержки**, а не очевидная ошибка исполнения: gross PnL до комиссий слегка положительный, но комиссии на порядок выше gross PnL.
4. Направленная модель сама по себе слабая: OOS AUC около 0.54–0.56. Сигнал `p_up >= 0.5 -> LONG`, иначе `SHORT` не содержит нейтральной зоны и генерирует много сделок.
5. По текущему прогону нельзя заключать, что volatility forecasting бесполезен. Можно заключить, что текущий gate поверх текущего directional signal и текущих параметров не создаёт положительного net expectancy.

**Рекомендация:** пока не оптимизировать CatBoost volatility model и не переносить агента в live. Сначала провести аудит unit economics/backtest assumptions, затем проверить directional strategy без комиссии, с реалистичной комиссией и slippage, с ограничением частоты/уверенности сигналов. После этого повторить gate test.

## 2. Что именно было сделано

В ноутбуке использован следующий экспериментальный дизайн:

- Ticker: `YDEX`.
- Dollar Bars с `DOLLAR_THRESHOLD = 10_000_000`.
- 474 признака из текущего JERICHON feature pipeline.
- CUSUM threshold `0.001`.
- Directional labels: Triple Barrier, `PT_SL=(1,1)`, vertical horizon 50, target window 55. TIME outcomes исключались из directional classifier.
- Volatility target:
  \[
  \sigma*{T}^{(50)} = \operatorname{std}(r*{T+1}, \ldots, r\_{T+50})
  \]
  То есть прогнозируется стандартное отклонение следующих 50 доходностей. Для обучения используется `log(future_sigma)`, а `target_end_ts` применяется для purging.
- Три expanding walk-forward OOS-фолда:
  - WF1: 9–22 октября;
  - WF2: 22–29 октября;
  - WF3: 29 октября – 17 ноября.
- Сравнивались Rolling, EWMA и CatBoost volatility forecast.
- Directional CatBoost оставался одинаковым для всех gate-вариантов. Менялся только допуск сделки по прогнозу волатильности.
- Порог Q25/Q50/Q75 рассчитывался на train-period, а не на OOS.
- Backtest использовал canonical JERICHON engine: сигнал на закрытии бара T, исполнение на открытии T+1; при касании TP и SL в одном баре приоритет у SL.

Это правильная постановка для первого изолированного теста: volatility forecast не подменял directional model и не менял TP/SL target.

## 3. Главный результат: equity curves

![OOS compounded equity curves](results_mark_1/equity_curves_oos.png)

Как читать график:

- `no_filter` — красная линия: все directional signals.
- `forecast_vol_q25` — зелёная: торгуем почти все сигналы, кроме самых низких прогнозов волатильности.
- `forecast_vol_q50` — оранжевая: допускаем только сигналы выше медианного train-vol threshold.
- `forecast_vol_q75` — синяя: допускаем только верхний квартиль прогнозной волатильности.

Здесь **сходство линий не является целью**. Нас интересует, улучшает ли gate итоговую экономику стратегии: выше конечная equity, меньше drawdown, приемлемое число сделок и стабильность между фолдами.

В этом прогоне линии расходятся прежде всего из-за разного количества сделок. Чем строже порог, тем меньше сделок и тем меньше накопленный убыток. Это ещё не доказательство того, что volatility model выбирает прибыльные сделки.

### Численные результаты

| Strategy         | Compounded return | Trades | Win rate | Profit factor | Expectancy / trade |
| ---------------- | ----------------: | -----: | -------: | ------------: | -----------------: |
| no_filter        |           -83.54% |  2,457 |   41.15% |         0.371 |          -0.07398% |
| forecast_vol_q25 |           -79.13% |  2,118 |   40.79% |         0.379 |          -0.07482% |
| forecast_vol_q50 |           -32.25% |    515 |   41.17% |         0.403 |          -0.07668% |
| forecast_vol_q75 |            -4.50% |     58 |   37.93% |         0.302 |          -0.07925% |

![Compounded returns by volatility gate](results_mark_1/strategy_returns.png)

### Интерпретация

- Q25 почти не помогает: сделок всё ещё 2,118, а expectancy остаётся отрицательным.
- Q50 существенно снижает количество сделок и уменьшает суммарный убыток, но expectancy одной сделки не улучшается.
- Q75 даёт самую ровную equity curve и наименьший общий убыток, но всего 58 сделок за три фолда. Profit factor 0.30 и expectancy -0.079% говорят, что отобранные сделки в среднем всё ещё плохие.
- WF1 для Q75 вообще не содержит сделок; 39 сделок пришлись на WF2 и 19 — на WF3. Это слишком маленькая выборка для сильного вывода.

Важно: в таблице нет «нулевой прибыльности отдельных сделок». Победившие сделки есть. Проблема в том, что средняя прибыль и частота выигрышей не компенсируют средний убыток и торговые расходы.

## 4. Почему equity падает: аудит комиссий и unit economics

В ноутбуке задано:

```python
BACKTEST_PARAMS = dict(
    barrier_mode="target",
    pt_mult=2.4,
    sl_mult=1.5,
    vertical_horizon=60,
    commission=0.0004,
    slippage=0.0,
    position_fraction=1.0,
)
```

В canonical execution engine комиссия рассчитывается за обе стороны сделки:

\[
fees = (|qty \cdot entry| + |qty \cdot exit|) \cdot commission
\]

При `commission=0.0004` это примерно **0.08% round trip** от notional, если entry и exit близки по цене. При `position_fraction=1.0` номинал каждой новой позиции составляет около 100% текущей equity; при этом стандартный лимит gross leverage у `BacktestConfig` равен 3.0, то есть несколько позиций могут суммарно увеличить экспозицию до 3x.

В trade ledger обнаружено:

| Strategy         | Trades | Gross PnL, RUB | Fees, RUB | Net PnL, RUB | Gross PF |
| ---------------- | -----: | -------------: | --------: | -----------: | -------: |
| no_filter        |  2,457 |       +112,274 | 1,461,557 |   -1,349,284 |    1.084 |
| forecast_vol_q25 |  2,118 |        +97,478 | 1,298,113 |   -1,200,635 |    1.081 |
| forecast_vol_q50 |    515 |        +16,561 |   364,406 |     -347,845 |    1.044 |
| forecast_vol_q75 |     58 |           +404 |    45,964 |      -45,560 |    1.010 |

![Gross PnL vs commissions](results_mark_1/gross_pnl_vs_fees.png)

Это ключевой диагностический результат: **до комиссии gross PF всех стратегий немного выше 1, но после комиссии net PF падает примерно до 0.30–0.40**. Gross edge очень мал, а заложенные расходы его полностью уничтожают.

Средняя комиссия на сделку по trade ledger составляет примерно 595–792 RUB. Для масштаба: у первого показанного трейда notional около 1 млн RUB, комиссия около 800 RUB за round trip. Это соответствует текущей формуле движка.

### Это ошибка бэктеста?

По доступным диагностическим CSV не видно явной ошибки исполнения:

- `same_bar_violations = 0` во всех folds/стратегиях;
- entries совпадают с числом закрытых trades;
- engine исполняет сигнал на следующем открытии;
- SL-first применяется при касании обоих барьеров;
- сделки закрываются по TP, SL или reverse; vertical exits в этих фолдах не понадобились.

Но это **не полный аудит корректности**. Нужно отдельно подтвердить:

1. что `0.0004` — действительно ваша комиссия на одну сторону, а не round-trip rate;
2. что комиссии должны начисляться именно на полный номинал каждой стороны;
3. что 100% equity на вход и до 3x aggregate gross leverage соответствуют желаемому режиму;
4. что Dollar Bars и `bar_ts` не теряют наблюдения из-за `drop_duplicates("bar_ts")` в подготовке bars/backtest. В текущем OOS directional CSV дублирующихся event timestamps не обнаружено, но это не заменяет проверку исходного `bars` до deduplication.

**Пока не менять формулу комиссий в движке.** Сначала сверить ставку с реальными тарифами брокера и единицами, затем запустить sensitivity analysis на 0, 1/2/4 bps per side и фактическом slippage. Нулевая комиссия нужна только как диагностический верхний предел, не как реалистичный результат.

## 5. Качество прогноза волатильности

Файл `volatility_forecast_metrics.csv` содержит 7,042 OOS наблюдения.

| Model    | MAE log-sigma | RMSE log-sigma | R² log-sigma | Spearman |        QLIKE |
| -------- | ------------: | -------------: | -----------: | -------: | -----------: |
| Rolling  |        0.2310 |         0.3028 |      -0.1188 |   0.4824 |     -12.8936 |
| EWMA     |        0.2234 |         0.2936 |      -0.0520 |   0.4998 |     -12.9023 |
| CatBoost |    **0.2157** |     **0.2791** |   **0.0495** |   0.3343 | **-12.9410** |

![Spearman comparison](results_mark_1/volatility_spearman.png)

### Что это значит

Метрики отвечают на разные вопросы:

- MAE/RMSE log-sigma: насколько близок численный прогноз к фактической будущей волатильности.
- R²: насколько модель улучшает объяснение вариации log-sigma относительно среднего.
- Spearman: насколько правильно модель ранжирует периоды от более спокойных к более волатильным.
- QLIKE: loss-функция для прогноза variance; сравнивать её нужно между моделями на одинаковых OOS observations и с одинаковой реализацией формулы.

CatBoost лучше по ошибке масштаба и QLIKE, но хуже по Spearman. Для gate, который принимает решение `forecast_sigma >= threshold`, ранжирование особенно важно. Поэтому нельзя объявить CatBoost безусловным победителем только по MAE/RMSE.

### Стабильность по фолдам

| Fold | Rolling Spearman | EWMA Spearman | CatBoost Spearman |
| ---- | ---------------: | ------------: | ----------------: |
| WF1  |           0.4121 |        0.4421 |        **0.5056** |
| WF2  |           0.4271 |    **0.4481** |            0.1776 |
| WF3  |           0.0777 |        0.1205 |        **0.2847** |

![Volatility forecast rank correlation by fold](results_mark_1/volatility_by_fold.png)

CatBoost хорошо ранжировал будущую волатильность в WF1, резко просел в WF2 и восстановился в WF3. EWMA стабильнее в WF1–WF2, но слабеет в WF3. Это признак regime sensitivity и основание увеличить OOS историю, а не подбирать модель по этим трём фолдам.

## 6. Как читать второй график (forecast vs actual)

Если имеется в виду scatter `CatBoost forecast vs actual future sigma`, то это не две временные линии, а облако точек:

- X — прогноз CatBoost;
- Y — фактическая волатильность следующих 50 Dollar Bars;
- пунктирная диагональ `y=x` — идеальная калибровка.

Хороший результат — точки в среднем расположены вдоль диагонали, без систематического завышения или занижения. Чем ближе облако к диагонали и чем меньше вертикальный разброс, тем лучше численный прогноз.

Но есть два разных свойства:

- **Calibration:** средняя фактическая sigma близка к средней прогнозной sigma.
- **Ranking:** более высокий прогноз действительно соответствует более высокой будущей sigma.

Для gate важны оба, но ранжирование критично. Поэтому decile calibration и Spearman нужно смотреть вместе. Просто «похожие линии» на графике временных рядов не являются достаточным критерием.

## 7. Directional model — отдельное узкое место

`walk_forward_diagnostics.csv`:

| Fold | Direction AUC | Balanced accuracy | Test events | Resolved test events |
| ---- | ------------: | ----------------: | ----------: | -------------------: |
| WF1  |        0.5551 |            0.5421 |         777 |                  748 |
| WF2  |        0.5456 |            0.5388 |         750 |                  729 |
| WF3  |        0.5361 |            0.5263 |         968 |                  951 |

AUC постепенно снижается от WF1 к WF3. Это слабый, но не нулевой directional signal.

Сейчас торговая логика присваивает сторону каждому событию:

- `p_up >= 0.5` → LONG;
- `p_up < 0.5` → SHORT.

То есть даже вероятность 0.5001 превращается в полноценную сделку. Нейтральной зоны нет, а число сделок достигает 2,457. Это нужно проверить до изменения volatility gate: возможно, directional agent должен выдавать `NO_TRADE`, если вероятность недостаточно далека от 0.5.

## 8. Что делать дальше — приоритетный план

### Шаг 1. Проверка комиссии и sizing — до любого ML tuning

Сделать отдельный диагностический прогон на тех же OOS сигналах и тех же folds:

- commission = 0 только как upper-bound контроль;
- 1, 2 и 4 bps per side;
- slippage = 0, затем реалистичные оценки;
- position_fraction = 0.10 / 0.25 / 0.50 / 1.00;
- проверить `max_gross_leverage` и фактический `max_gross_exposure`.

Нужно отдельно показать gross return, net return, fees, turnover, средний notional, число одновременных позиций, max drawdown. Никакой оптимизации параметров по итоговому OOS делать нельзя: это диагностическая sensitivity analysis.

### Шаг 2. Проверить directional signal без volatility gate

Сделать neutral-zone тест, например:

- LONG только при `p_up >= 0.55`, SHORT только при `p_up <= 0.45`;
- остальные события — NO_TRADE.

Порог 0.55/0.45 — только стартовая диагностическая гипотеза, не подобранный оптимум. Затем отдельно проверить 0.60/0.40. Все thresholds должны калиброваться только на train/validation, а не на OOS.

### Шаг 3. Разделить два вопроса о volatility model

1. Умеет ли модель предсказывать будущую sigma? Сравнивать CatBoost, EWMA, rolling по QLIKE, Spearman, MAE/RMSE и calibration.
2. Помогает ли прогноз sigma выбирать сделки? Сравнивать gate на одинаковых directional signals, при одинаковом sizing, costs и folds.

Не следует считать успешным volatility agent только потому, что он уменьшает число сделок или просадку. Он должен улучшать risk-adjusted economics при заранее зафиксированном минимуме сделок.

### Шаг 4. Проверить interaction: volatility × directional confidence

Volatility не обязана сама по себе предсказывать направление сделки. Более осмысленная гипотеза:

- низкая прогнозная волатильность + слабая directional confidence → NO_TRADE;
- высокая прогнозная волатильность + высокая directional confidence → candidate trade;
- высокая волатильность + слабая confidence → не обязательно торговать: это может быть просто хаотичный рынок.

Проверить 2D conditional expectancy / PF / trade count по двум независимым осям: forecast-vol bucket и `abs(p_up - 0.5)`.

### Шаг 5. GARCH vs Gaussian Processes

Это следующий отдельный исследовательский файл. Использовать тот же target `future_sigma`, H=50, те же folds и тот же OOS timestamp set. Сравнить:

- EWMA / RiskMetrics;
- GARCH(1,1), затем при необходимости GJR-GARCH/EGARCH;
- Gaussian Process regression (с ограничением вычислительной сложности);
- CatBoost.

Сначала сравнить forecasting metrics и stability; только затем подключать победителя к тому же trading gate.

### Шаг 6. Больше истории и тикеров

YDEX на период около пяти недель — недостаточная основа для вывода о стабильности. После диагностики повторить тест на нескольких ликвидных инструментах и более длинном периоде. Не выбирать тикеры по результату этого OOS; заранее зафиксировать список.

## 9. Итоговое решение по Volatility Agent

**Статус: исследование продолжается; в live не интегрировать.**

Что уже доказано:

- CatBoost может прогнозировать часть вариации будущей волатильности;
- gate Q50/Q75 сокращает количество сделок и уменьшает убыток относительно no_filter на этом периоде;
- текущий net результат отрицательный.

Что пока не доказано:

- что CatBoost лучше EWMA как ranker для gate;
- что gate выбирает сделки с положительным expectancy;
- что стратегия имеет положительное net expectancy после реалистичных издержек;
- что результат переносится на другие рыночные режимы и инструменты.

**Следующий эксперимент должен быть не «подобрать лучший q», а проверить, почему gross edge почти нулевой и почему комиссия в несколько раз превышает gross PnL.** После этого уже имеет смысл сравнивать GARCH и Gaussian Processes.

---

## 10. Источники в репозитории

- [Research notebook — VOLATILITY_AGENT_01](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/JERICHON_VOLATILITY_AGENT_01.ipynb)
- [Strategy summary](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/strategy_results_summary.csv)
- [Strategy by fold](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/strategy_results_by_fold.csv)
- [Volatility forecast metrics](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/volatility_forecast_metrics.csv)
- [Volatility metrics by fold](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/volatility_forecast_by_fold.csv)
- [Walk-forward diagnostics](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/walk_forward_diagnostics.csv)
- [Trade asymmetry by volatility bucket](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/trade_asymmetry_by_vol_bucket.csv)
- [Directional quality by volatility bucket](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/directional_quality_by_vol_bucket.csv)
- [Full OOS trade ledger](https://github.com/alexandr-kravtsov/quant_finances/blob/main/research/volatility/mark_1/results_mark_1/oos_trades_with_volatility.csv)
