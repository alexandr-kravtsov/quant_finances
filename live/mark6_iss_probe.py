"""Read-only MOEX REST vs ISS+ STOMP probe. No broker or strategy calls."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import ssl
import time
from urllib.parse import quote, quote_plus
import base64
from threading import Lock
from zoneinfo import ZoneInfo

MSK = ZoneInfo('Europe/Moscow')
URL = 'wss://iss.moex.com/infocx/v3/websocket'
REQUIRED = {'TRADENO', 'TRADETIME', 'PRICE', 'QUANTITY', 'BUYSELL'}


def frame(command, headers):
    if any('\n' in str(v) or '\r' in str(v) or '\0' in str(v) for v in headers.values()):
        raise ValueError('Invalid STOMP header')
    return (command + '\n' + ''.join(f'{k}:{v}\n' for k,v in headers.items()) + '\n\0').encode()


def frames(message):
    if isinstance(message, bytes): message = message.decode('utf-8')
    for part in message.split('\0'):
        part = part.lstrip('\r\n')
        if not part: continue
        head, sep, body = part.replace('\r\n','\n').partition('\n\n')
        lines = head.split('\n')
        headers = dict(line.split(':',1) for line in lines[1:] if ':' in line)
        yield lines[0], headers, body if sep else ''


def stats(values):
    a=sorted(values)
    if not a: return {'n':0}
    def q(p):
        i=(len(a)-1)*p; lo=int(i); hi=min(lo+1,len(a)-1)
        return round(a[lo]+(a[hi]-a[lo])*(i-lo),3)
    return dict(n=len(a),p50=q(.5),p95=q(.95),p99=q(.99),max=round(a[-1],3))


def event_time(row, received):
    # Never substitute SYSTIME/UPDATETIME for trade time.
    raw=row.get('TRADETIME')
    if not raw: return None
    raw=str(raw)
    if re.fullmatch(r'\d{2}:\d{2}:\d{2}(\.\d+)?',raw):
        day=row.get('TRADEDATE') or row.get('SYSTIME')
        if not day: return None  # date cannot be certified
        raw=str(day)[:10]+'T'+raw
    try:
        dt=datetime.fromisoformat(raw.replace('Z','+00:00'))
        if dt.tzinfo is None: dt=dt.replace(tzinfo=MSK)
        delta=dt.astimezone(timezone.utc)-datetime(1970,1,1,tzinfo=timezone.utc)
        fraction=re.search(r"\.(\d+)",raw)
        ns=int((fraction.group(1)+"000000000")[:9]) if fraction else 0
        return (delta.days*86400+delta.seconds)*10**9+ns
    except (ValueError,TypeError,OverflowError): return None


def canonical(row, received):
    if not REQUIRED <= row.keys(): return None
    try:
        ident=row['TRADENO']
        if isinstance(ident,(float,bool)) or not re.fullmatch(r'\d+',str(ident)): return None
        t=event_time(row,received); p=float(row['PRICE']); q=float(row['QUANTITY'])
        side={'B':1,'S':-1}.get(str(row['BUYSELL']).upper())
        if t is None or not (0<p<float('inf') and 0<q<float('inf')) or side is None:return None
        return int(ident),t,p,q,side
    except (ValueError,TypeError,OverflowError): return None


def redact(value,secrets):
    if isinstance(value,dict): return {k:redact(v,secrets) for k,v in value.items() if not re.search('password|passcode|token|authorization|cookie|login',str(k),re.I)}
    if isinstance(value,list): return [redact(v,secrets) for v in value]
    if isinstance(value,str):
        variants=set()
        for secret in secrets:
            if secret:
                secret=str(secret)
                variants.update((secret,quote(secret,safe=''),quote_plus(secret),json.dumps(secret,ensure_ascii=False)[1:-1]))
        for secret in sorted(variants,key=len,reverse=True):
            if secret: value=value.replace(secret,'[REDACTED]')
    return value


def read_credentials(path, demo=False):
    """Use exact dotenv values; never expand ${...} inside credentials."""
    from dotenv import dotenv_values
    if demo: return dict(domain='DEMO',login='guest',passcode='guest')
    vals=dotenv_values(path,interpolate=False,encoding='utf-8-sig') if Path(path).is_file() else {}
    def get(key):
        return vals.get(key) if key in vals else os.getenv(key)
    login=get('MOEX_WS_LOGIN'); password=get('MOEX_WS_PASSCODE')
    if not login or not password:
        raise ValueError('Set non-empty MOEX_WS_LOGIN and MOEX_WS_PASSCODE in API.env')
    if login!=login.strip(): raise ValueError('MOEX_WS_LOGIN has leading/trailing whitespace; check API.env')
    credentials=dict(domain='passport',login=login,passcode=password)
    frame('CONNECT',credentials)  # validate before network calls; do not strip password
    return credentials


def server_error(headers,body,secrets):
    # Do not log request headers or credentials. Server response may echo them.
    safe=redact({'message':str(headers.get('message','')),
                 'code':str(headers.get('code',headers.get('error-code',''))),
                 'body':str(body)},secrets)
    return {k:v[:limit] for k,limit in [('message',2000),('code',300),('body',4000)] for v in [safe[k]]}


async def auth_probe(credentials,ctx,log,connect_fn=None):
    """Exactly one documented CONNECT, no subscriptions or REST calls."""
    if connect_fn is None:
        from websockets import connect as connect_fn
    domain=credentials['domain']; result={'domain':domain,'status':'ERROR','stage':'HANDSHAKE'}
    try:
        a=time.perf_counter()
        async with connect_fn(URL,subprotocols=['STOMP'],ssl=ctx,open_timeout=15,close_timeout=2,max_size=16*1024*1024,ping_interval=None) as ws:
            result['handshake_ms']=round((time.perf_counter()-a)*1000,3)
            result['stage']='CONNECT'; a=time.perf_counter()
            await ws.send(frame('CONNECT',credentials))
            deadline=time.monotonic()+15
            while True:
                msg=await asyncio.wait_for(ws.recv(),max(.001,deadline-time.monotonic()))
                for cmd,h,body in frames(msg):
                    if cmd=='ERROR':
                        result.update(status='AUTH_ERROR',server=server_error(h,body,log.secrets)); break
                    if cmd=='CONNECTED':
                        try: metadata=json.loads(body) if body else {}
                        except ValueError: metadata=body
                        result.update(status='CONNECTED',metadata=redact(metadata,log.secrets)); break
                else:
                    if time.monotonic()>=deadline: raise asyncio.TimeoutError('No CONNECT response')
                    continue
                result['auth_ms']=round((time.perf_counter()-a)*1000,3); break
    except Exception as e:
        result.update(status='ERROR',error=redact(f'{type(e).__name__}: {e}',log.secrets))
    log.write('auth_check',**result)
    print('AUTH',domain,result['status'],json.dumps({k:v for k,v in result.items() if k not in ('domain','status','metadata')},ensure_ascii=False),flush=True)
    return result


class Log:
    def __init__(self,path,secrets): self.path=path; self.secrets=secrets; self.lock=Lock()
    def write(self,kind,**data):
        with self.lock, self.path.open('a',encoding='utf-8') as f: f.write(json.dumps(redact(dict(kind=kind,**data),self.secrets),ensure_ascii=False,allow_nan=False)+'\n')


async def websocket_probe(ticker,destination,credentials,ctx,deadline,log,records):
    from websockets import connect
    result=dict(ticker=ticker,destination=destination,status='NO_DATA',columns=[],message_types={},messages=0,rows=0,valid_trade_rows=0)
    counts=Counter(); cols=set(); arrivals=[]; ping=[]; ages=[]; auth=False; last=None
    try:
        a=time.perf_counter()
        async with connect(URL,subprotocols=['STOMP'],ssl=ctx,open_timeout=15,close_timeout=2,max_size=16*1024*1024,ping_interval=20) as ws:
            result['handshake_ms']=(time.perf_counter()-a)*1000
            a=time.perf_counter(); await ws.send(frame('CONNECT',credentials))
            while not auth:
                msg=await asyncio.wait_for(ws.recv(),15)
                for cmd,h,body in frames(msg):
                    if cmd=='ERROR':
                        result['server']=server_error(h,body,log.secrets); log.write('ws_error',ticker=ticker,destination=destination,**result['server']); result['status']='AUTH_ERROR'; print('AUTH ERROR',ticker,destination,json.dumps(result['server'],ensure_ascii=False),flush=True); return result
                    if cmd=='CONNECTED':
                        auth=True; result['auth_ms']=(time.perf_counter()-a)*1000
                        try: metadata=json.loads(body) if body else {}
                        except ValueError: metadata=body
                        log.write('connected',ticker=ticker,destination=destination,metadata=metadata)
            await ws.send(frame('SUBSCRIBE',{'id':'probe','receipt':'probe','destination':destination,'selector':f'TICKER="MXSE.TQBR.{ticker}"'}))
            a=time.perf_counter()
            async def pings():
                while time.monotonic()<deadline:
                    try:
                        t=time.perf_counter(); pong=await ws.ping(); await asyncio.wait_for(pong,5); ping.append((time.perf_counter()-t)*1000)
                    except Exception: return
                    await asyncio.sleep(10)
            task=asyncio.create_task(pings())
            try:
                while time.monotonic()<deadline:
                    try: msg=await asyncio.wait_for(ws.recv(),max(.01,deadline-time.monotonic()))
                    except asyncio.TimeoutError: break
                    received=time.time_ns(); mono=time.monotonic()
                    for cmd,h,body in frames(msg):
                        if cmd in ('ERROR','CLOSED'):
                            result['server']=server_error(h,body,log.secrets); log.write('ws_error',ticker=ticker,destination=destination,**result['server']); result['status']=cmd; print('SUBSCRIPTION ERROR',ticker,destination,json.dumps(result['server'],ensure_ascii=False),flush=True); return result
                        if cmd!='MESSAGE': continue
                        if 'first_message_ms' not in result: result['first_message_ms']=(time.perf_counter()-a)*1000
                        packet=json.loads(body); fields=[str(c).upper() for c in packet.get('columns',[])]; cols.update(fields)
                        typ=packet.get('properties',{}).get('type','unknown'); counts[typ]+=1
                        rows=packet.get('data',[]); result['messages']+=1; result['rows']+=len(rows); result['status']='DATA'
                        log.write('ws_packet',ticker=ticker,destination=destination,recv_ns=received,packet=packet)
                        if typ=='updates':
                            if last is not None: arrivals.append((mono-last)*1000)
                            last=mono
                            for row in rows:
                                if not isinstance(row,list) or len(row)!=len(fields):continue
                                c=canonical(dict(zip(fields,row)),received)
                                if c:
                                    result['valid_trade_rows']+=1; ages.append((received-c[1])/1e6)
                                    records.setdefault((ticker,destination),[]).append((*c,received))
            finally:
                task.cancel(); await asyncio.gather(task,return_exceptions=True)
    except Exception as e:
        result['status']='ERROR'; result['error']=redact(f'{type(e).__name__}: {e}',log.secrets)
    finally:
        result.update(columns=sorted(cols),missing_fields=sorted(REQUIRED-cols),message_types=dict(counts),ping_rtt_ms=stats(ping),update_interval_ms=stats(arrivals),trade_age_ms=stats(ages))
        print('WS',ticker,destination,result['status'], 'messages',result['messages'], 'trade rows',result['valid_trade_rows'],flush=True)
    return result


def rest_probe(ticker,deadline,log,records,poll):
    from src.data.providers.algopack_provider import AlgoPackProvider
    from src.agents.executor.market_data import Tape
    provider=AlgoPackProvider(mock=False,verify_ssl=True); tape=Tape(provider,ticker)
    result={'ticker':ticker,'errors':0,'polls':0,'new_trades':0}; durations=[]; ages=[]; newest=[]; ready=False
    try:
        while time.monotonic()<deadline:
            a=time.monotonic()
            try:
                day=datetime.now(MSK).date().isoformat(); z=tape.read(day); received=time.time_ns(); ms=(time.monotonic()-a)*1000
                if not ready:
                    result['initial_load_ms']=ms; result['initial_rows']=len(z); ready=True
                else:
                    durations.append(ms); result['polls']+=1; result['new_trades']+=len(z)
                    if len(z):
                        newest.append((received-int(z.t.iloc[-1]))/1e6)
                        for row in z.itertuples(index=False):
                            c=(int(row.tradeno),int(row.t),float(row.price),float(row.quantity),int(row.s),received)
                            records.setdefault(ticker,[]).append(c); ages.append((received-c[1])/1e6)
                        log.write('rest_batch',ticker=ticker,recv_ns=received,rows=[list(c) for c in records[ticker][-len(z):]])
                log.write('rest_poll',ticker=ticker,elapsed_ms=ms,rows=len(z),initial=not bool(durations),recv_ns=received)
            except Exception as e:
                result['errors']+=1; log.write('rest_error',ticker=ticker,error=type(e).__name__+': '+str(e))
            time.sleep(max(.05,poll-(time.monotonic()-a)))
    finally: provider.close()
    result.update(poll_duration_ms=stats(durations),trade_age_ms=stats(ages),newest_trade_age_ms=stats(newest),mode=tape.mode)
    print('REST',ticker,result,flush=True);return result


def compare(rest,ws):
    # Compare only the intersection of observed trade-ID ranges, not startup/backfill.
    if not rest or not ws:return {'status':'INSUFFICIENT_TRADE_DATA'}
    r={x[0]:x for x in rest}; w={}; conflicts=0; duplicates=0
    for x in ws:
        if x[0] in w:
            duplicates+=1; conflicts+=int(w[x[0]][:5]!=x[:5]); continue
        w[x[0]]=x
    low=max(min(r),min(w)); high=min(max(r),max(w)); ri={k for k in r if low<=k<=high}; wi={k for k in w if low<=k<=high}; common=ri&wi
    mismatch=sum(r[k][1:5]!=w[k][1:5] for k in common)
    return dict(status='OBSERVED_OVERLAP' if common else 'NO_OVERLAP',matched_ids=len(common),rest_only=len(ri-wi),ws_only=len(wi-ri),field_mismatches=mismatch,ws_duplicates=duplicates,ws_conflicting_duplicates=conflicts,ws_out_of_order=sum(b[0]<a[0] for a,b in zip(ws,ws[1:])),rest_minus_ws_receive_ms=stats([(r[k][5]-w[k][5])/1e6 for k in common]))


async def main(args):
    from dotenv import load_dotenv
    from src.agents.executor.market_data import moex_verify
    load_dotenv('API.env',override=True,interpolate=False,encoding='utf-8-sig')
    credentials=read_credentials('API.env',args.demo)
    ctx=ssl.create_default_context(); ca=moex_verify()
    if isinstance(ca,str):ctx.load_verify_locations(cafile=ca)
    out=Path('data/diagnostics/iss_probe')/datetime.now(MSK).strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    login=credentials['login']; password=credentials['passcode']
    log=Log(out/'events.jsonl',[login,password,base64.b64encode(f'{login}:{password}'.encode()).decode(),os.getenv('ALGOPACK_TOKEN'),os.getenv('ALGOPACK_API_KEY')]); rest={}; ws={}
    print('REPORT',out,flush=True)
    checks=[]
    if args.auth_only and not args.demo:
        checks.append(await auth_probe(dict(domain='DEMO',login='guest',passcode='guest'),ctx,log))
    checks.append(await auth_probe(credentials,ctx,log))
    report=dict(auth_mode=credentials['domain'],auth_checks=checks)
    if args.auth_only or checks[-1]['status']!='CONNECTED':
        report['status']='AUTH_ONLY' if args.auth_only else 'BENCHMARK_NOT_STARTED'
        (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('REPORT',out/'summary.json',flush=True)
        return 0 if checks[-1]['status']=='CONNECTED' else 1
    deadline=time.monotonic()+args.seconds
    jobs=[asyncio.to_thread(rest_probe,t,deadline,log,rest,args.poll) for t in args.tickers]
    jobs += [websocket_probe(t,d,credentials,ctx,deadline,log,ws) for t in args.tickers for d in args.destinations]
    results=await asyncio.gather(*jobs,return_exceptions=True)
    safe=[redact(str(r),log.secrets) if isinstance(r,BaseException) else r for r in results]
    comparison=[dict(ticker=t,destination=d,**compare(rest.get(t,[]),ws.get((t,d),[]))) for t in args.tickers for d in args.destinations]
    report=dict(auth_mode=credentials['domain'],auth_checks=checks,duration_requested_s=args.seconds,results=safe,comparison=comparison,warning='Snapshot/aggregate data are not individual trades; no overlap is not proof of missing entitlement. No live execution approval.')
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2));print('REPORT',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tickers',nargs='+',default=['GAZP','ROSN']);p.add_argument('--seconds',type=int,default=300);p.add_argument('--poll',type=float,default=2);p.add_argument('--destinations',nargs='+',default=['MXSE.securities','MXSE.trades']);p.add_argument('--demo',action='store_true');p.add_argument('--auth-only',action='store_true',help='Check DEMO and passport sequentially, without market-data requests');a=p.parse_args()
    if a.seconds<30 or a.poll<1 or any(not re.fullmatch('[A-Z0-9]+',t) for t in a.tickers):p.error('seconds >=30, poll >=1, uppercase ticker required')
    raise SystemExit(asyncio.run(main(a)))
