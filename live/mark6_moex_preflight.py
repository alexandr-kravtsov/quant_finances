"""Read-only MOEX connectivity check. No broker requests or model orders."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
from src.agents.executor.market_data import lot_size, _get

def main():
    from src.data.providers.algopack_provider import AlgoPackProvider, ENDPOINTS
    parser=argparse.ArgumentParser();parser.add_argument('--tickers',nargs='+',required=True);parser.add_argument('--date',default=datetime.now(ZoneInfo('Europe/Moscow')).date().isoformat());args=parser.parse_args()
    provider=AlgoPackProvider(mock=False,verify_ssl=True);failed=False
    try:
        for t in args.tickers:
            try: print(f'{t} ISS LOTSIZE OK: {lot_size(t)}',flush=True)
            except Exception as exc: print(f'{t} ISS FAILED: {type(exc).__name__}: {exc}',flush=True);failed=True
            try:
                url=provider.base_url+ENDPOINTS['trades'].format(ticker=t)
                r=_get(provider._session,url,params={'from':args.date,'till':args.date,'start':0,'limit':5000},timeout=provider.timeout);r.raise_for_status();payload=r.json()
                if 'trades' not in payload:raise RuntimeError('Missing trades block')
                rows=payload['trades'].get('data',[]);cursor=payload.get('trades.cursor',{}).get('data',[])
                print(f'{t} AlgoPack HTTPS OK: date={args.date}, page_rows={len(rows)}, cursor={cursor[:1]}',flush=True)
                if not cursor or len(cursor[0])<3:
                    print(f'{t} TAPE NOT READY: missing trade cursor; no completeness guarantee',flush=True);failed=True
                elif not rows: print(f'{t} EMPTY PAGE: no trades returned; check active session/date',flush=True)
            except Exception as exc: print(f'{t} AlgoPack FAILED: {type(exc).__name__}: {exc}',flush=True);failed=True
    finally:provider.close()
    return int(failed)

if __name__=='__main__':raise SystemExit(main())
