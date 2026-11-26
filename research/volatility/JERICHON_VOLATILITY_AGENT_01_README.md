# JERICHON — Volatility Agent 01

## Протокол исследования прогноза волатильности и volatility filtering

---

## 1. Цель

Создать первую исследовательскую версию Volatility Agent — отдельного агента мультиагентной системы JERICHON, который прогнозирует будущую реализованную волатильность и передаёт другим агентам оценку рыночной активности.

Проверяются две самостоятельные вещи:

1. Есть ли в информации, доступной на close Dollar Bar `T`, предсказуемая информация о волатильности следующих `h` Dollar Bars?
2. Улучшает ли применение этого прогноза в качестве gate итоговую OOS доходность уже существующей стратегии?

Второй вопрос важен даже в том случае, если качество directional CatBoost (AUC, balanced accuracy) почти не изменится. Волатильностный фильтр может менять экономику сделок через их условное распределение доходностей, а не через улучшение предсказания направления.

## 2. Гипотезы

### H1. Предсказуемость будущей волатильности

На основе `X(T)` можно прогнозировать реализованную волатильность будущего интервала:

\[
\sigma*T^{(H)} = \operatorname{std}(r*{T+1}, \ldots, r\_{T+H})
\]

где `r_t = log(C_t / C_{t-1})`, а `H = 50` Dollar Bars по умолчанию.

Проверяем:

- ошибку прогноза;
- rank correlation между прогнозом и будущей realized volatility;
- QLIKE;
- качество на отдельных walk-forward folds;
- превосходство над простыми причинными baseline.

### H2. Экономическая ценность фильтрации

Сравниваем одну и ту же стратегию:

- без volatility filter;
- с допуском сделки, если forecast sigma выше 25-го перцентиля train realized volatility;
- выше 50-го перцентиля;
- выше 75-го перцентиля.

Пороги рассчитываются отдельно для каждого fold только по обучающей истории.

Целевая метрика — compounded OOS `total_return` после комиссии и slippage. Дополнительно обязательны Max Drawdown, число сделок, Profit Factor, Win Rate, Expectancy и worst-fold return.

### H3. Асимметрия сделок

Проверяем, как forecast volatility связана с:

- средней прибыльной сделкой;
- средней убыточной сделкой;
- payoff ratio;
- Profit Factor;
- Win Rate;
- expectancy.

Положительный total return может возникнуть даже без заметного улучшения классификатора, если фильтр меняет асимметрию распределения PnL.

### H4. Условное качество текущей модели

Проверяем AUC и balanced accuracy неизменённого CatBoost на low/mid/high forecast-volatility buckets.

### H5. Volatility Agent как координатор

Проверяем возможность сформировать три состояния:

- `PAUSE` — не разрешать новые сделки;
- `NORMAL` — стандартный режим;
- `ACTIVE` — разрешать обычные сигналы / активный режим.

Это пока исследовательская схема, а не заранее утверждённые правила исполнения.

---

## 3. Методы

### 3.1. Forecast target

В момент `T` рассчитывается стандартное отклонение следующих `H` логарифмических доходностей:

\[
y*T = \operatorname{std}(r*{T+1:T+H})
\]

В коде target строится прямым проходом по будущим окнам, а для каждого наблюдения фиксируется `target_end_ts`. Это позволяет явно удалить из train все строки, чей target horizon пересекает начало validation fold.

Это прогноз volatility на H-bar горизонте, а не попытка восстановить будущую волатильность задним числом для принятия текущего решения.

### 3.2. Baseline forecasting models

- trailing rolling standard deviation;
- EWMA volatility;
- CatBoostRegressor на log realized volatility.

CatBoost обучается на полном наборе 474 causal features, если feature inventory проходит strict check.

### 3.3. Базовая model

Directional CatBoost остаётся отдельной моделью. В notebook зафиксирован ранее использовавшийся конфиг:

- `iterations=200`;
- `depth=5`;
- `learning_rate=0.05`;
- `subsample=0.8`;
- `random_seed=13`.

Если в текущем репозитории основной CatBoost имеет другую конфигурацию, перед запуском следует заменить эти параметры на точные действующие параметры. Нельзя подбирать их по результатам volatility filter.

target:

- `DOWN / lower barrier first = 0`;
- `UP / upper barrier first = 1`;
- `TIME` исключается из classifier training.

На каждом walk-forward fold базовая модель обучается только на прошлых событиях, чьи `t1` строго меньше начала validation.

### 3.4. Walk-forward и purging

Используются expanding folds:

- WF1: 50–65% временной истории;
- WF2: 65–80%;
- WF3: 80–95%.

В каждом fold:

- volatility train observations с `target_end_ts >= validation_start` удаляются;
- directional train events с `t1 >= validation_start` удаляются;
- imputers не обучаются на validation/test данных (CatBoost использует собственную обработку NaN);
- test predictions формируются только на будущем временном интервале.

При короткой истории fold может быть пропущен или notebook остановится с понятной ошибкой. Не следует уменьшать требования к purging ради получения красивой таблицы.

### 3.5. Backtest

Для всех сравниваемых вариантов используется один canonical backtest engine.

- сигнал — после close `T`;
- исполнение — open `T+1`;
- одна и та же OOS prediction stream;
- один и тот же EWM target, полученный из существующего Triple Barrier labeler;
- одни и те же TP/SL multipliers, vertical horizon, commission, slippage и sizing;
- volatility forecast применяется только как gate.

**Почему не использовать predicted sigma как TP/SL target в основном сравнении?** Это изменило бы сразу два фактора: разрешение сделки и ширину барьеров. В этом эксперименте мы изолируем эффект фильтрации. Отдельный тест adaptive barriers можно сделать после.

---

## 4. Метрики

### Forecast quality

- `MAE(log sigma)`;
- `RMSE(log sigma)`;
- `R²(log sigma)`;
- Spearman rank correlation;
- Pearson correlation;
- QLIKE.

QLIKE рассчитывается на variance scale:
\[
QLIKE = \frac{1}{N}\sum_t \left(\log(\hat{\sigma}\_t^2) + \frac{\sigma_t^2}{\hat{\sigma}\_t^2}\right)
\]

Меньше — лучше.

### Trading quality

- compounded OOS `total_return`;
- worst-fold return;
- Max Drawdown;
- total trades;
- Win Rate;
- Profit Factor;
- Expectancy;
- average win;
- average loss;
- payoff ratio;
- same-bar execution violations.

### Conditional analysis

- AUC / balanced accuracy по volatility buckets;
- trade expectancy и payoff по forecast-volatility buckets.

---

## 5. Как оценивать результаты

### Сценарий A: CatBoost volatility forecast превосходит EWMA/rolling, а filter повышает OOS return

Это главный положительный результат. Но он должен быть устойчив на нескольких folds, а не объясняться одним коротким периодом. Следующий шаг — новый untouched OOS период и проверка sensitivity к costs.

### Сценарий B: volatility forecast точен, но filter не улучшает return

Волатильность предсказуема, но её прогноз не даёт полезного торгового допуска сам по себе. Следует анализировать interaction с direction confidence, asymmetry, spread/costs и market regimes.

### Сценарий C: filter улучшает return, но forecast quality не превосходит baseline

Возможно, работает простая persistence/volatility clustering, а CatBoost не добавляет ценности. Тогда более сложная модель не оправдана; сравнивать нужно с лучшим статистическим baseline.

### Сценарий D: улучшение только на одном fold или при малом количестве сделок

Результат не считается подтверждением. Проверить чувствительность, минимальный trade count, worst-fold return и новый OOS период.

### Сценарий E: AUC не изменился, но total_return вырос

Это не провал. Это один из центральных сценариев H2: volatility agent улучшает economic selection, не улучшая базовую модель.

---

## 6. Следующий этап: GARCH vs Gaussian Processes

Отдельный notebook должен сравнить на одинаковых:

- target definition;
- horizon `H`;
- features/information set;
- temporal folds;
- OOS timestamps.

Модели:

- EWMA / RiskMetrics;
- GARCH(1,1);
- при необходимости GJR-GARCH / EGARCH;
- Gaussian Process Regression;
- CatBoost volatility forecaster.

Оценка:

- QLIKE;
- MAE/RMSE log-sigma;
- Spearman;
- calibration;
- fold stability;
- downstream total_return при одинаковом trading gate.

Для Gaussian Processes отдельно контролировать вычислительную сложность и scaling features. Это самостоятельная исследовательская работа, а не дополнительная ветка, которую нужно незаметно включать в текущий backtest.
