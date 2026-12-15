# JERICHON — P0 stability (PAPER only)

Base: main 932cf7c67b9d2dec6d72f08a2cc3e81640093764 plus the previously delivered Runtime Latency patch (newer ALOR tape/engine/UI). Stop Streamlit; unpack at repo root. Keep previous files, models and API.env. No broker writes.

## Changes
- All ALOR historical pages and instrument lookup share a process-wide read limiter, retries with backoff and Retry-After; bounded attempts; 401 refreshes token once, 403 fails. 429 is no longer immediately fatal. Server limits are not guaranteed by the chosen conservative spacing (0.5 s).
- A genuinely late trade is not silently discarded and the 500 ms watermark is not enlarged. If PAPER is flat and the same acknowledged socket is healthy, rebuild from the observed tape with all received IDs, including late data; disarm reference and PAPER while rebuilding, require a new post-cutover live tick. Limit three recoveries per run. Reference results across recovery epochs are not golden parity. PAPER ledger is retained. If position open, conflicting ID, overflow, reconnect, clock jump or day change: fail closed; position remains unresolved, never invent a close.
- 23:00 close in PAPER requires a real observed fresh post-cutoff trade (still a proxy, not executable BBO). Otherwise unresolved. Stop does not close positions. Broker orders are not integrated.
- Audit events: http_retry, late_trade, recovery_start/end, halt; raw batches preserve receipt and native timestamps when available. Export via Terminal. Late data recovery cannot prove absence of missed messages. Full-day bootstrap, automatic reconnect with gap reconciliation, persistent position restoration and continuous clock recalibration remain unfinished. No live approval.

## Checks (Windows CMD)
```
set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q tests/test_mark6_stability.py tests/test_mark6_alor_tape.py tests/test_mark6_alor_clock.py tests/test_mark6_alor_runtime.py
python -m src.agents.executor.replay --ticker GAZP
python -m src.agents.executor.parity --ticker GAZP --day 2026-12-01 --alor data/alor_verify/20261209_195358_619271/2026-12-01_GAZP_alor.parquet --out data/diagnostics/parity/GAZP_20261201
```
PowerShell: `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"`. Adjust ALOR path to the actual local cache. Repeat parity with ROSN, SMLT, etc. Five preceding local sessions needed. Keep model version pins. The local parity CLI compares same warmup reference (MOEX) for raw common IDs, native vs floor-second, sealed vs ordinary feed, full tapes, timestamps, features, regimes, probabilities, mu, targets, reference trace and PnL. It is not a full reproduction of the actual live bounded snapshot; the existing replay command compares original notebook checkpoints. No exact PnL target for PAPER and reference. No credentials in archives. For live logs use full JSONL for each ticker, not screenshots alone. 

Validation here: 111 passed / 11 skipped in reconstructed repository, synthetic fixtures, no network/credentials. Actual exports/data/checkpoints and pinned Windows environment were unavailable. Real golden parity, pause/resume and session rollover end-to-end, broker BBO PAPER and reconnect reconciliation remain gates, not claimed complete.
