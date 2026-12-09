# Mark 6.6: ALOR verification without AlgoPack API

Read-only diagnostics. No changes to models, Executor, terminal, orders, MOEX provider or API.env. Requires the existing `live/mark6_alor_probe.py` from the ALOR Probe archive and existing `src/agents/executor/features.py` and `market_data.py`. Python 3.12, pandas 2.2.x, NumPy, requests, python-dotenv, websockets and the project's parquet engine. Use the same environment as JERICHON. No additional packages are needed if the old probe and parquet already work.

## 1. Live latency (run during trading)

```powershell
python -m live.mark6_alor_verify --mode latency --tickers GAZP ROSN --seconds 90
```

Uses `ALOR_REFRESH_TOKEN` from `API.env`, never the AlgoPack token. Stops after the requested capture plus bounded before/after clock samples (network timeouts may add time). No system clock changes. The test samples two NTP sources (`time.windows.com`, `time.google.com`), three samples per host before and after the WS capture. UDP/123 can be blocked; this is reported, not treated as zero offset. `--ntp` can specify alternative trusted NTP hosts. Public NTP is not authenticated; agreement across hosts is diagnostic evidence, not an exchange-grade clock certification. The authorized ALOR `/md/v2/time` method is sampled five times before and after; seconds resolution, no guaranteed exchange synchronization. Bounds assume truncation to seconds and server sampling within the request; they are indicative only. See https://alor.dev/docs/api/http/md-v-2-time-get and https://alor.dev/docs/api/usage/limits-and-recommendations.

- `local_minus_ntp_ms`: positive = Windows clock ahead. Estimated offset only if two hosts agree before and after, RTT <= 200 ms, spread <= 100 ms and no large wall-clock change during capture. Otherwise null; do not assume clock error is zero.
- `age_time_ms`: arrival clock minus ALOR `time`, excluding historical snapshot messages.
- `age_timestamp_ms`: arrival clock minus ALOR `timestamp` (Unix milliseconds).
- `timestamp_minus_time_ms`: difference of the two event timestamps; the second is not documented as publication time.
- `ntp_corrected_age_*`: illustrative offset-corrected measurements when there is consistent NTP evidence. Does not correct the Executor or modify system time. A negative corrected age is a warning, not something to clip.
- `ws_ping_rtt_ms`: WebSocket ping/pong round trip, not market-event age.

If NTP estimates +3300 ms and raw age is 3340 ms, the approximate corrected age is 40 ms. If NTP is near zero, both ALOR event timestamps agree and raw age is 3340 ms, the apparent delay remains in the source/transport/receiver path, not necessarily in ALOR alone. If the two event timestamps differ, investigate time semantics with matching MOEX trades. No live relative MOEX speed comparison in this test: it deliberately has no dependency on the broken API.

## 2. Compare locally stored MOEX raw trades

```powershell
python -m live.mark6_alor_verify --mode history --tickers GAZP ROSN --days 3
```

Automatically scans `data/` for `trades.parquet` with a ticker and ISO date as parent path components, especially `data/realtime/<TICKER>/<YYYY-MM-DD>/trades.parquet`. Excludes diagnostic/live_state directories. Uses the latest three *shared* completed dates with usable data, trying up to ten candidate dates by default. Local folder dates must correspond to the trading day; rows are filtered by actual Moscow calendar date. Existing historical probe caches `YYYY-MM-DD_TICKER_alor.parquet` are found in `data/diagnostics/alor_probe/<run>/`, `data/alor_probe/<run>/`, or `data/<run>/`. For custom paths:

```powershell
python -m live.mark6_alor_verify --mode history --tickers GAZP ROSN --moex-root data/realtime --alor-cache data/diagnostics/alor_probe/20261209_193329_125787 --days 3
```

To compare specific dates, only if local MOEX files exist for those dates:

```powershell
python -m live.mark6_alor_verify --mode history --tickers GAZP ROSN --dates 2026-12-06 2026-12-07 2026-12-08
```

If local data are older than the cache, fetches the matching completed date from ALOR HTTP history (using ALOR only). If a local file does not exist, reports NO_LOCAL_MOEX; never silently fetches MOEX. No API credentials at all are needed for cached matched dates. For another directory pass `--moex-root PATH`. Other tickers require `--lot TICKER=SIZE`; GAZP=10 and ROSN=1 are from the prior user's lot-size report, not refreshed on the network. The code only supports TQBR equities and does not infer a different board/market.

Results include source paths, number of rows removed in normalization, comparison of entire files and overlapping time interval, ID coverage both directions, Jaccard, field equality and signed time difference, multiset composition (ns/ms/100ms/1s, ignoring ID and/or time), quantity scaling and direction alternatives. No scaling or direction flip is applied automatically. Raw features are compared using the existing feature code on common five-second decision buckets and each exported window. This does not certify full pipeline/model prediction equivalence or local file completeness. Exact identity and high distribution similarity are not interchangeable. No matching days is an incomplete result, not a pass.

## 3. Optional: inspect old recorded WS data without contacting either API

```powershell
python -m live.mark6_alor_verify --mode saved --tickers GAZP ROSN --saved-ws data/diagnostics/alor_probe/20261209_193329_125787
```

Compares `time` and `timestamp` and their raw arrival ages. If local MOEX trade files exist for the capture day, compares WS records with local MOEX limited to the captured event-time interval. No retroactive application of current clock offset. A missing MOEX file is reported separately.

## Output

`data/diagnostics/alor_verify/<run>/history_summary.json`, `latency_summary.json` or `saved_ws_summary.json` depending on mode. Live mode additionally exports the new captured trades (parquet, or CSV if parquet engine is absent). Send the JSON reports, not the token or API.env. Keep the prior ALOR probe and historical caches. Stop Streamlit during the latency benchmark to reduce load. No files need deleting.

## Tests

```powershell
python -m pytest -q tests/test_mark6_alor_verify.py tests/test_mark6_alor_probe.py
```

17 tests passed in the preparation environment: seven new tests + ten previous tests. Mocked parquet reads and network/clock responses; no actual credentials, live market connection, or on-disk parquet engine in the preparation environment. The full JERICHON runtime and actual local history are not tested by this archive. No live-order approval implied.
