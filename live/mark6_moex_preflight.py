"""Read-only MOEX connectivity + actual Tape pagination check. No broker requests."""
import argparse
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from src.agents.executor.market_data import lot_size, Tape, warm_history


def main():
    from src.data.providers.algopack_provider import AlgoPackProvider
    parser=argparse.ArgumentParser(description='Verify MOEX TLS, lot size and trade pagination')
    parser.add_argument('--tickers',nargs='+',required=True)
    parser.add_argument('--date',default=datetime.now(ZoneInfo('Europe/Moscow')).date().isoformat(),help='Current MSK trading date; live trades endpoint is not a historical archive')
    parser.add_argument('--check-history',action='store_true',help='Also validate five local warm-up sessions')
    parser.add_argument('--root',default='.',help='Repository root for local history')
    args=parser.parse_args()
    provider=AlgoPackProvider(mock=False,verify_ssl=True);failed=False
    try:
        for t in args.tickers:
            if args.check_history:
                try:
                    refs,dates=warm_history(args.root,t,args.date)
                    print(f'{t} HISTORY OK: dates={dates}, reference_rows={[len(x) for x in refs]}',flush=True)
                except Exception as exc:
                    print(f'{t} HISTORY FAILED: {type(exc).__name__}: {exc}',flush=True);traceback.print_tb(exc.__traceback__);failed=True
            try:
                print(f'{t} ISS LOTSIZE OK: {lot_size(t)}',flush=True)
            except Exception as exc:
                print(f'{t} ISS FAILED: {type(exc).__name__}: {exc}',flush=True);failed=True
            try:
                tape=Tape(provider,t)
                print(f'{t} AlgoPack: reading initial tape for {args.date} (may require multiple pages)',flush=True)
                started=time.monotonic();z=tape.read(args.date)
                if z.empty:
                    print(f'{t} NO TRADES: mode={tape.mode}; check active session/date; continuity not tested',flush=True)
                    failed=True;continue
                print(f'{t} TAPE OK: mode={tape.mode}, rows={len(z)}, first={z.tradeno.iloc[0]}, last={z.tradeno.iloc[-1]}, seconds={time.monotonic()-started:.2f}',flush=True)
                delta=tape.read(args.date)
                ts=pd.Timestamp(tape.last[0],unit='ns',tz='UTC').tz_convert('Europe/Moscow')
                lag=(pd.Timestamp.now(tz='UTC')-ts).total_seconds()
                print(f'{t} CONTINUATION OK: new_rows={len(delta)}, total={tape.offset}, last_ts={ts}, lag_seconds={lag:.3f}',flush=True)
                if lag>5 or lag<0:
                    print(f'{t} FRESHNESS NOT CONFIRMED: check session/feed delay/system clock (5s research limit)',flush=True)
            except Exception as exc:
                print(f'{t} AlgoPack FAILED: {type(exc).__name__}: {exc}',flush=True);traceback.print_tb(exc.__traceback__);failed=True
    finally:provider.close()
    return int(failed)


if __name__=='__main__':raise SystemExit(main())
