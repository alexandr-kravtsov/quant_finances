"""Read-only BCS inspection. Prints schema keys/counts, never private values.
No create/edit/cancel calls. Run locally after reviewing API.env.
"""
import argparse
from .bcs_client import BCSClient


def describe(value):
    if isinstance(value,dict):return {k:describe(v) for k,v in value.items()}
    if isinstance(value,list):return {'count':len(value),'first_schema':describe(value[0]) if value else None}
    return type(value).__name__


def run(tickers):
    import json
    c=BCSClient(verify_ssl=True)
    host='https://be.broker.ru'
    try:
        calls=[('portfolio',lambda:c._request('GET',host+'/trade-api-bff-portfolio','/api/v1/portfolio')),('limits',lambda:c._request('GET',host+'/trade-api-bff-limit','/api/v1/limits')),('active_orders',lambda:c.search_orders({'orderStatus':[3],'tickers':tickers,'classCodes':['TQBR']}))]
        for ticker in tickers:
            calls.append((ticker+' BBO',lambda t=ticker:c._request('GET',host+'/trade-api-market-data-connector','/api/v1/order-book',params={'ticker':t,'classCode':'TQBR','depth':1})))
        calls.append(('session',lambda:c._request('GET',host+'/trade-api-information-service','/api/v1/trading-schedule/status',params={'classCode':'TQBR'})))
        failed=False
        for name,fn in calls:
            try:print(name,json.dumps(describe(fn()),ensure_ascii=False))
            except Exception as exc:
                # Exception messages may contain a broker response with sensitive data.
                code=getattr(getattr(exc,'response',None),'status_code',None);print(name,'FAILED',type(exc).__name__,'HTTP',code);failed=True
        if failed:raise SystemExit(1)
    finally:c.session.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tickers',nargs='+',required=True);run(p.parse_args().tickers)
