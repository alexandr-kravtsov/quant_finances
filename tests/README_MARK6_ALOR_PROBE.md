# JERICHON — ALOR market data probe

Только чтение. Никаких заявок, пополнений, изменения Executor, моделей или существующих parquet. Боевой контур нужен для **реальных данных**, а не для отправки заявок. Секреты не выводятся в отчет. Не добавляйте `API.env` в Git.

## Запуск (PowerShell из корня JERICHON)

Добавьте в существующий `API.env` строку `ALOR_REFRESH_TOKEN='ваш_боевой_refresh_токен'`. Оставьте `ALGOPACK_TOKEN` и сертификаты MOEX. AccessToken запрашивается автоматически через POST JSON на https://oauth.alor.ru/refresh и кешируется на 25 минут. Не нужен логин, пароль или номер портфеля.

```powershell
python -m pytest -q tests/test_mark6_alor_probe.py
python -m live.mark6_alor_probe --mode preflight --tickers GAZP ROSN --seconds 30
python -m live.mark6_alor_probe --mode all --tickers GAZP ROSN --seconds 180
```

Preflight: одна WS-сессия, две подписки, до 20 сообщений по каждому тикеру или 30 секунд. Снимок последних сделок допустим для проверки полей, но исключен из расчета LIVE-задержки. Если нет библиотек: `python -m pip install websockets` (остальные зависимости уже использует JERICHON: pandas, numpy, requests, python-dotenv, parquet engine). Не обновляйте версии CatBoost, numpy, pandas и sklearn.

`all` сначала измеряет текущий поток, затем историю. Для отдельного запуска:

```powershell
python -m live.mark6_alor_probe --mode live --tickers GAZP ROSN --seconds 300
python -m live.mark6_alor_probe --mode history --tickers GAZP ROSN
python -m live.mark6_alor_probe --mode history --tickers GAZP ROSN --dates 2026-12-07 2026-12-08 2026-12-04
```

Последняя команда — пример явного задания трех дат, а не утверждение о наличии торгов в эти дни. По умолчанию сканируются до десяти предыдущих календарных дат MSK, пока не найдены три даты с непустыми ответами ALOR. Выходные с реальными сделками не отбрасываются. MOEX: сначала локальный `data/realtime/<ticker>/<YYYY-MM-DD>/trades.parquet`, при его отсутствии — существующий `Tape.read(day)`. Если API не возвращает историю или локальный файл неполный, покрытие нельзя считать покрытием всей сессии. Отчет показывает источник и количество строк; при отсутствии сравнимых трех дней статус INCOMPLETE. Можно выбрать другие три дня с сохраненными MOEX-файлами.

ALOR history: `/md/v2/Securities/MOEX/{ticker}/alltrades/history`, UTC from/to в секундах, страницы limit=20000 (допустимо до 50000), offset, total, пауза между страницами. Контроль повторных ID, пустых страниц и изменения total. Отбор дня по MSK. Для живого потока: `/ws`, `AllTradesGetAndSubscribe`, `Simple`, MOEX/TQBR, `includeVirtualTrades=false`. Параметр `depth` задан только для preflight.

## Как читать результаты

`data/diagnostics/alor_probe/<timestamp>/summary.json` — общий отчет; `live_summary.json` и `history_summary.json` — независимые этапы, сохраняются по мере завершения. В той же папке сохранены диагностические parquet (CSV при отсутствии parquet engine). Не копировать в основной датасет. Время `t` и `received_ns` — int64 Unix ns; `ts`/`TRADETIME` — timezone-aware MSK, `TRADENO`, `TRADEPRICE`, `QUANTITY`, `BUYSELL`, `SECID`, `BOARDID` — адаптированные поля. ID ALOR пока только кандидат на TRADENO. Не пересчитываем объем, не инвертируем стороны автоматически.

- `moex_id_coverage_pct`, `alor_id_coverage_pct`, `id_jaccard_pct`: совпадение ID в обе стороны и относительно объединения.
- `matched_ids`: по совпавшим ID доля совпадений цены, объема, стороны, времени; signed/abs timestamp delta, отношение объемов. `all_five_exact_pct_of_moex` — точное совпадение всех полей (цена с абсолютным допуском 1e-8). `common_id_rank_equal_pct` — совпадение хронологического ранга общих ID, а не подтверждение исходного порядка доставки.
- `composition_hypotheses`: multiset совпадение без ID по цене, количеству, стороне и временным корзинам 1ns/1ms/100ms/1s. Сохраняет кратность одинаковых сделок. Проверяет гипотезы единиц объема 1, lot_size, 1/lot_size и смены стороны; это диагностика, не автоматическая подгонка. Границы корзин могут разделять близкие сделки; высокая доля не доказывает тождество последовательности.
- `composition_ignoring_time_and_id`: только сходство состава цена/количество/сторона, слабее остальных тестов.
- `raw_feature_comparison`: девять исходных признаков Mark 6.6 через существующий `window_features` с W из strategy.json; сравнение по общей 5-секундной корзине. Не тест полного набора 26 признаков CatBoost, кластеризации, прогнозов или доходности.
- `ws_age_ms`, `rest_age_ms`: возраст события на момент получения приложением; p50/p95/p99/min/max. WS использует time ALOR, REST — t из Tape. Это не сетевой пинг. Синхронизируйте часы Windows; отрицательные значения сохраняются для диагностики.
- `rest_newest_trade_age_ms`: возраст последней сделки в каждом непустом poll; `rest_poll_ms`: полная длительность вызова Tape; `ws_ping_rtt_ms`: один WebSocket ping, не биржевая задержка.
- `rest_minus_ws_receive_ms`: разница времени получения одной записи на одном компьютере по совпавшему ID, положительное значение означает ALOR раньше. `alor_matched_age_ms` и `moex_matched_age_ms` используют единую временную метку MOEX для общих ID. Проверить совпадение цены/объема/стороны прежде чем интерпретировать сравнение ID.
- REST начальный прогрев исключен из измерений; WS идет параллельно, сравнение только по общему интервалу после REST READY и WS ACK. REST еще опрашивается 20 секунд после окончания WS (настраивается --drain), чтобы получить запаздывающие сделки. Границы окна и неуспевшие пакеты могут снижать покрытие. Остановившийся REST-поток не блокирует завершение программы бесконечно: фоновые daemon threads ограничены при завершении; их состояние записано в отчете. Ctrl+C сохраняет завершенные этапы и попытку частичного live-отчета; повторный Ctrl+C может прервать запись.

## Критерии решения

Не утверждать, что поток пригоден, только по AUTH OK/WS ACK/наличию пяти полей. Проверить высокий ID overlap и двустороннее покрытие, отсутствие конфликтов и необъяснимых пропусков, одинаковые цены/объем/стороны, время и порядок, исходные признаки, существенно меньшие paired latency и приемлемый p95. Если ID различаются, composition служит лишь диагностикой. Не считать локальный parquet заведомо полным. Перед интеграцией потребуются live replay, проверка разрывов/восстановления и полный тест прогнозов/политики. На период сравнения остановить Terminal, выбрать активную торговую сессию.

## Документация

- https://alor.dev/docs/api/access/authorization/access-token
- https://alor.dev/docs/api/websocket/data-subscriptions/AllTradesGetAndSubscribe
- https://alor.dev/docs/api/http/md-v-2-securities-exchange-symbol-alltrades-history-get
- https://alor.dev/docs/api/websocket/data-subscriptions/overview
- https://alor.dev/docs/api/usage/limits-and-recommendations
