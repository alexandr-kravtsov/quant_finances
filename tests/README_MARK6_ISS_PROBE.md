# JERICHON — ISS+ WebSocket vs AlgoPack REST

Read-only diagnostic. No trading, no changes to Executor, models, policy, UI or BCS. Run from repository root with the latest working patches installed. Stop Terminal during measurement to avoid duplicate API load. Use a liquid trading session, synchronized Windows clock, and the same machine/network for both feeds.

## Run (PowerShell)

```powershell
python -c "import websockets; print(websockets.__version__)"
# Only if missing:
python -m pip install websockets
python -m pytest -q tests/test_mark6_iss_probe.py
python -m live.mark6_iss_probe --tickers GAZP ROSN --seconds 300
```

REST uses existing `ALGOPACK_TOKEN` / `ALGOPACK_API_KEY` from `API.env`, existing `AlgoPackProvider` and `Tape` with the current TLS helper `moex_verify`. ISS+ uses the documented STOMP CONNECT `domain=passport`, login and password from the MOEX account, not the REST token. Enter them at the prompts (password hidden), or optionally put `MOEX_WS_LOGIN` and `MOEX_WS_PASSCODE` in the local, gitignored `API.env`. Never send credentials in chat. No auth downgrade and no disabling TLS. `--demo` tests guest access only; never use guest results as evidence of paid entitlement. If running multiple subscriptions is rejected, repeat with one ticker and one destination:

```powershell
python -m live.mark6_iss_probe --tickers GAZP --destinations MXSE.securities --seconds 300
python -m live.mark6_iss_probe --tickers GAZP --destinations MXSE.trades --seconds 300
```

`MXSE.trades` is deliberately an **undocumented experimental probe**, not a confirmed available destination. The server CONNECTED metadata and ERROR messages are recorded; if metadata reveals a different trade destination, run with `--destinations <exact destination>`. `MXSE.securities` is documented; updates may only contain changed fields. A LAST/QTY/TIME update, an order book or a candle does not count as an individual execution.

## Output

`data/diagnostics/iss_probe/<timestamp>/summary.json` and `events.jsonl`. Send summary first; review events for personal information before sharing (credential values and credential-like keys are redacted; arbitrary server metadata may still be sensitive). No API.env copied.

All metrics ending `_ms` are milliseconds, p50/p95/p99/max. `handshake_ms` is WebSocket connection establishment including TLS, `auth_ms` STOMP authentication, `ping_rtt_ms` protocol round-trip, `first_message_ms` first MESSAGE after subscribe, `update_interval_ms` between incremental messages. `poll_duration_ms` is complete REST Tape.read including normalization and pagination (not network-only RTT); `initial_load_ms` is separate. `trade_age_ms` is event time to local observation, not RTT. REST `newest_trade_age_ms` is per nonempty poll. No age estimate from snapshot or last-price update masquerading as trade. WS event time must include date or have a supplied exchange date; SYSTIME is only used for date, not event time. The probe does not reconstruct partial messages into trades.

When both feeds produce individual trades, compare common TRADENO in the intersection of observed ranges. `rest_minus_ws_receive_ms > 0` means WS was seen first. Field mismatches compare exact timestamp, price, quantity and direction. Missing IDs, repeated/conflicting IDs and order violations are reported. This is a sample-level comparison, not proof of full tape completeness; no overlap/quiet session is inconclusive. The REST initial full-day load is excluded, and it may consume much of the requested interval; repeat with a longer interval if there are few samples. No automatic live approval. Local clock adjustments, OS scheduling, disk logging, exchange timestamp granularity and server rate limits can affect results. Poll calls in progress may extend run beyond requested duration. Separate WS connections isolate subscription errors but add load; repeat single destination if needed.

## Decision

Do not migrate unless the authorized stream provides every individual execution, the five required fields (TRADENO, TRADETIME with reliable date, PRICE, QUANTITY, BUYSELL), matching unit/time/order semantics and an observed latency advantage. Test reconnect/gap recovery and full strategy parity separately before changing Executor. Faster aggregate securities updates are useful for display only, not a substitute for trades.

Official references:
- https://moexalgo.github.io/docs/websocket/websocket/
- https://moexalgo.github.io/docs/websocket/docs/websocket-ru/
- https://moexalgo.github.io/docs/description/realtime/
- https://moexalgo.github.io/docs/examples/library-examples/websocket/streams/securities/

## Обновление авторизации

Быстрая проверка, без REST и подписок на потоки:

```powershell
python -m live.mark6_iss_probe --auth-only
```

Сначала одна попытка DEMO/guest, затем одна попытка passport. `--demo --auth-only` проверяет только гостевой режим. Коды ошибки, стадия HANDSHAKE/CONNECT и отфильтрованный ответ сервера выводятся в консоль и summary.json. Выход 1 означает, что последний CONNECT не был успешным. Пароль не выводится; известные значения секретов удаляются из ответа, но перед пересылкой всё равно проверь отсутствие персональных данных. Не пересылай API.env.

Учётные данные берутся из API.env с приоритетом над переменными окружения, без подстановки `${...}`. Не меняй пароль для теста, если нет необходимости. Для паролей с пробелами и `#` используй корректное quoting dotenv (одинарные кавычки, если внутри нет одиночной кавычки). Запускай из корня репозитория. При отсутствии обязательных значений программа сообщает об ошибке, не запрашивая пароль интерактивно.

Если DEMO CONNECTED, а passport AUTH_ERROR — транспорт работоспособен, но шлюз отказал в платной авторизации. Это не доказывает неверность пароля: уточни права на ISS+ и привязку подписки к MOEX Passport у algopack@moex.com. Если оба режима не подключаются — смотри стадию и код ошибки. Отказ DEMO сам по себе не доказывает сетевую проблему. При passport CONNECTED запусти обычный benchmark; перед запуском он также выполняет один предварительный CONNECT и прекращает работу при отказе. Полный benchmark по-прежнему проверяет подписки отдельно.

Официальное описание: https://moexalgo.github.io/docs/websocket/websocket/ . SSL не отключается. Торговое ядро и REST-провайдер не менялись. Проверка авторизации на моках не подтверждает права реального аккаунта.
