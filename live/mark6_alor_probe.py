"""Read-only ALOR vs AlgoPack benchmark; no orders, no executor changes."""
from __future__ import annotations
import argparse, asyncio, json, math, os, re, threading, time, uuid
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
from src.agents.executor.alor_http import GATE
from dotenv import dotenv_values

MSK = ZoneInfo('Europe/Moscow')
NS = 10**9
COLS = ['day','t','tradeno','price','quantity','s']
WS = 'wss://api.alor.ru/ws'
API = 'https://api.alor.ru'
AUTH = 'https://oauth.alor.ru/refresh'


def emit(*args): print(*args, flush=True)
def safe_error(exc):
    # Avoid logging request URLs, headers, server bodies or arbitrary exceptions containing secrets.
    if isinstance(exc,requests.HTTPError) and exc.response is not None: return f'HTTP {exc.response.status_code}'
    msg=str(exc)
    prefixes=('New MSK day;', 'ALOR read retry exhausted:', 'ALOR cooldown exceeds retry budget', 'ALOR request cancelled', 'ALOR token exchange HTTP','No AccessToken','ALOR history ','Unexpected ALOR history','ALOR total changed','ALOR page exceeds','Repeated ALOR ID','Empty ALOR page','Missing ALGOPACK_TOKEN','Missing ALGOPACK_API_KEY','Local parquet has no rows','ALOR subscription HTTP','TRADENO pagination','TRADENO anchor','TRADENO overlap','MOEX TLS verification failed','Missing AlgoPack trades','Empty trade page','Invalid/duplicate/out-of-order','AlgoPack ignored reverse','Trade watermark','Tape cursor','Cursor overlap','Missing/invalid AlgoPack')
    return msg if any(msg.startswith(p) for p in prefixes) else type(exc).__name__
def empty(): return pd.DataFrame({k:pd.Series(dtype='object' if k=='day' else 'float64' if k=='price' else 'int64') for k in COLS})
def pct(n,d): return round(100*n/d,6) if d else None

def stats(x):
    a=np.asarray(x,dtype=float); a=a[np.isfinite(a)]
    return dict(n=len(a), p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),minimum=float(a.min()),maximum=float(a.max())) if len(a) else {'n':0}

def write_json(path, data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def exact_int(v):
    if isinstance(v,bool) or not re.fullmatch(r'[0-9]+',str(v)): raise ValueError('Non-integer trade ID/quantity')
    n=int(v)
    if not 0<n<2**63: raise ValueError('Trade ID/quantity out of range')
    return n

def alor_row(d,ticker):
    if d.get('symbol')!=ticker or d.get('board')!='TQBR': raise ValueError('Unexpected symbol/board')
    t=pd.Timestamp(d['time'])
    if t.tzinfo is None or pd.isna(t): raise ValueError('ALOR time missing timezone')
    p=float(d['price']); q=exact_int(d['qty']); s={'buy':1,'sell':-1}[d['side'].lower()]
    if not math.isfinite(p) or p<=0: raise ValueError('Invalid price')
    return dict(day=t.tz_convert(MSK).date().isoformat(),t=int(t.value),tradeno=exact_int(d['id']),price=p,quantity=q,s=s)

def frame(rows):
    return pd.DataFrame(rows) if len(rows) else empty()

def canonical(df):
    """Keep first arrival, detect rather than hide conflicting duplicates."""
    if df.empty: return df.copy(),dict(rows=0,duplicates=0,conflicting_ids=0,arrival_inversions=0)
    d=df.copy(); dup=d.duplicated(['day','tradeno'],keep=False)
    conflicts=int(d.loc[dup].groupby(['day','tradeno'])[['t','price','quantity','s']].nunique().gt(1).any(axis=1).sum()) if dup.any() else 0
    unique=d.drop_duplicates(['day','tradeno'],keep='first')
    inversions=int((unique.t.diff()<0).sum()+((unique.t.diff()==0)&(unique.tradeno.diff()<0)).sum())
    return unique.sort_values(['t','tradeno'],kind='stable').reset_index(drop=True),dict(rows=len(d),duplicates=len(d)-len(unique),conflicting_ids=conflicts,arrival_inversions=inversions)

def signature_counts(df, bucket, factor=1., flip=1):
    # Multiset, not set: identical trades at same timestamp can occur repeatedly.
    return Counter(zip(df.t.astype('int64')//bucket, df.price.round(8), (df.quantity*factor).round(8),df.s*flip))

def compare(a,m,lot=1):
    a,qa=canonical(a); m,qm=canonical(m)
    result={'alor':qa,'moex':qm,'alor_unique':len(a),'moex_unique':len(m)}
    z=a.merge(m,on=['day','tradeno'],suffixes=('_a','_m'))
    n=len(z); result.update(common_ids=n,moex_id_coverage_pct=pct(n,len(m)),alor_id_coverage_pct=pct(n,len(a)),id_jaccard_pct=pct(n,len(a)+len(m)-n))
    if n:
        dt=(z.t_a-z.t_m)/1e6
        result['matched_ids']={'price_equal_pct':pct(int(np.isclose(z.price_a,z.price_m,rtol=0,atol=1e-8).sum()),n),'quantity_equal_pct':pct(int((z.quantity_a==z.quantity_m).sum()),n),'side_equal_pct':pct(int((z.s_a==z.s_m).sum()),n),'time_equal_pct':pct(int((dt==0).sum()),n),'time_within_1ms_pct':pct(int((dt.abs()<=1).sum()),n),'time_within_1s_pct':pct(int((dt.abs()<=1000).sum()),n),'time_signed_ms':stats(dt),'time_abs_ms':stats(dt.abs()),'moex_over_alor_qty':stats(z.quantity_m/z.quantity_a)}
        same=np.isclose(z.price_a,z.price_m,rtol=0,atol=1e-8)&(z.quantity_a==z.quantity_m)&(z.s_a==z.s_m)&(dt==0)
        result['all_five_exact_pct_of_moex']=pct(int(same.sum()),len(m))
        ids=set(z.tradeno); aa=a[a.tradeno.isin(ids)].tradeno.tolist(); mm=m[m.tradeno.isin(ids)].tradeno.tolist()
        result['common_id_rank_equal_pct']=pct(sum(x==y for x,y in zip(aa,mm)),n)
    # No automatic conversion or flipping: report competing hypotheses independently.
    candidates=[]
    for bucket in (1,10**6,10**8,NS):
        mc=signature_counts(m,bucket)
        for factor in sorted(set([1.,float(lot),1./lot])):
            for flip in (1,-1):
                ac=signature_counts(a,bucket,factor,flip); hits=sum((ac&mc).values())
                candidates.append(dict(bucket_ns=bucket,alor_qty_factor=factor,side_multiplier=flip,matched=hits,moex_coverage_pct=pct(hits,len(m)),alor_coverage_pct=pct(hits,len(a)),jaccard_pct=pct(hits,len(m)+len(a)-hits)))
    result['composition_hypotheses']=candidates
    # Time-free multiset is a distribution check, never proof of identical trades.
    mc=Counter(zip(m.price.round(8),m.quantity.round(8),m.s)); ac=Counter(zip(a.price.round(8),a.quantity.round(8),a.s)); hits=sum((ac&mc).values())
    result['composition_ignoring_time_and_id']={'matched':hits,'moex_coverage_pct':pct(hits,len(m)),'alor_coverage_pct':pct(hits,len(a)),'jaccard_pct':pct(hits,len(m)+len(a)-hits)}
    for key,x in [('alor',a),('moex',m)]:
        result[key].update(quantity_sum=float(x.quantity.sum()),buy_pct=pct(int((x.s==1).sum()),len(x)),first_t_ns=int(x.t.min()) if len(x) else None,last_t_ns=int(x.t.max()) if len(x) else None)
    return result,z

def features_compare(a,m,w):
    from src.agents.executor.features import arrays, decision_indices, window_features
    def get(x):
        x,_=canonical(x); t,p,q,s=arrays(x); ix=decision_indices(t)
        f=window_features(t,p,q,s,w,ix); f['bucket']=t[ix]//(5*NS); return f
    a=get(a); m=get(m); z=a.merge(m,on='bucket',suffixes=('_a','_m')); out={}
    for c in m.columns.drop('bucket'):
        x=z[c+'_a'].astype(float); y=z[c+'_m'].astype(float); valid=np.isfinite(x)&np.isfinite(y); x=x[valid]; y=y[valid]
        if len(x):
            corr=x.corr(y) if len(x)>1 and x.nunique()>1 and y.nunique()>1 else None
            out[c]=dict(n=len(x),equal_pct=pct(int(np.isclose(x,y,rtol=1e-5,atol=1e-7).sum()),len(x)),abs_error=stats(abs(x-y)),pearson=float(corr) if corr is not None and np.isfinite(corr) else None)
    return dict(window=w,common_decision_buckets=len(z),alor_buckets=len(a),moex_buckets=len(m),features=out)

class Alor:
    # One access token per credential in this process. Each instance retains its own HTTP session.
    _auth_lock=threading.Lock()
    _tokens={}
    def __init__(self,refresh):
        self.refresh=refresh; self.session=requests.Session(); self.token=None; self.expires=0
        self.stop_event=None; self.on_retry=None
    def _read(self,request):
        return GATE.call(request,self.stop_event,self.on_retry)
    def access(self):
        import hashlib
        key=hashlib.sha256(self.refresh.encode()).hexdigest()
        with self._auth_lock:
            cached=self._tokens.get(key)
            if cached and time.monotonic()<cached[1]:
                self.token,self.expires=cached;return self.token
            start=time.perf_counter()
            r=self._read(lambda:self.session.post(AUTH,json={'token':self.refresh},timeout=(8,20),allow_redirects=False))
            if r.status_code!=200:raise RuntimeError(f'ALOR token exchange HTTP {r.status_code}')
            payload=r.json(); self.token=payload.get('AccessToken') if isinstance(payload,dict) else payload if isinstance(payload,str) else None
            if not isinstance(self.token,str) or not self.token:raise RuntimeError('No AccessToken in ALOR response')
            self.expires=time.monotonic()+25*60;self._tokens[key]=(self.token,self.expires)
            emit('ALOR AUTH OK',round((time.perf_counter()-start)*1000,1),'ms');return self.token
    def invalidate(self,token):
        import hashlib
        key=hashlib.sha256(self.refresh.encode()).hexdigest()
        with self._auth_lock:
            if self._tokens.get(key,(None,))[0]==token:self._tokens.pop(key,None)
            self.expires=0
    def get(self,url,params=None,timeout=(8,35)):
        for attempt in range(2):
            token=self.access()
            r=self._read(lambda:self.session.get(url,params=params,headers={'Authorization':'Bearer '+token},timeout=timeout,allow_redirects=False))
            if r.status_code!=401 or attempt==1:return r
            self.invalidate(token)
    def page(self,ticker,params):
        url=f'{API}/md/v2/Securities/MOEX/{ticker}/alltrades/history'
        r=self.get(url,params)
        if r.status_code!=200:raise RuntimeError(f'ALOR history {ticker}: HTTP {r.status_code}')
        return r.json()

def history(alor,ticker,day,limit=20000):
    lo=pd.Timestamp(day,tz=MSK); hi=lo+pd.Timedelta(days=1); offset=0; total=None; rows=[]; fields=set(); seen=set()
    while True:
        payload=alor.page(ticker,{'instrumentGroup':'TQBR','from':int(lo.timestamp()),'to':int(hi.timestamp()),'limit':limit,'offset':offset,'format':'Simple'})
        if not isinstance(payload,dict) or not isinstance(payload.get('list'),list): raise RuntimeError('Unexpected ALOR history schema (expected total/list)')
        page=payload['list']; reported=int(payload['total'])
        if reported<0 or (total is not None and total!=reported): raise RuntimeError('ALOR total changed during historical pagination')
        total=reported
        if offset+len(page)>total: raise RuntimeError('ALOR page exceeds declared total')
        for d in page:
            fields.update(d); row=alor_row(d,ticker); key=(row['day'],row['tradeno'])
            if key in seen: raise RuntimeError('Repeated ALOR ID in history pages; pagination not trustworthy')
            seen.add(key); rows.append(row)
        offset+=len(page)
        emit('ALOR HISTORY',ticker,day,offset,'/',total)
        if offset==total: break
        if not page: raise RuntimeError('Empty ALOR page before total')
        time.sleep(.25)
    z=frame(rows); outside=int((z.day!=day).sum()); z=z[z.day==day].copy()
    return z,dict(total=total,outside_msk_day=outside,fields=sorted(fields),pages_complete=True)

def moex_provider(cfg):
    from src.data.providers.algopack_provider import AlgoPackProvider
    token=cfg.get('ALGOPACK_API_KEY') or cfg.get('ALGOPACK_TOKEN')
    if not token: raise RuntimeError('Missing ALGOPACK_API_KEY')
    return AlgoPackProvider(token=token,mock=False,verify_ssl=True,timeout=12,max_retries=1)

def moex_history(root,cfg,ticker,day):
    from src.agents.executor.market_data import Tape,_trade_input
    from src.agents.executor.features import normalize
    p=root/'data/realtime'/ticker/day/'trades.parquet'
    if p.is_file():
        raw=pd.read_parquet(p); z=normalize(_trade_input(raw)); outside=int((z.day!=day).sum()); z=z[z.day==day].copy()
        if z.empty: raise RuntimeError('Local parquet has no rows for requested day')
        return z,dict(source=str(p.relative_to(root)),raw_rows=len(raw),normalized_rows=len(z),outside_msk_day=outside,full_session_verified=False)
    provider=moex_provider(cfg)
    try:
        z=Tape(provider,ticker).read(day)
        return z,dict(source='AlgoPack Tape',full_session_verified=False)
    finally: provider.close()

def parquet(path,z,ticker):
    # Retain exact int64 IDs and ns, add MOEX-style columns plus the native research ts.
    out=z.rename(columns={'tradeno':'TRADENO','price':'TRADEPRICE','quantity':'QUANTITY'}).copy(); out['TRADENO']=out.TRADENO.astype('int64'); out['BUYSELL']=out.s.map({1:'B',-1:'S'}); out['ts']=pd.to_datetime(out.t,unit='ns',utc=True).dt.tz_convert(MSK); out['TRADETIME']=out.ts; out['SECID']=ticker; out['BOARDID']='TQBR'
    try: out.to_parquet(path,index=False)
    except ImportError:
        # For a fresh diagnostic-only environment without a parquet engine.
        out.to_csv(path.with_suffix('.csv'),index=False)

async def ws_capture(token,tickers,seconds,results,preflight=False):
    import websockets
    started=time.perf_counter(); guids={str(uuid.uuid4()):t for t in tickers}; fields={t:set() for t in tickers}; pending=set(tickers)
    for t in tickers: results[t].update(ws_rows=[],ws_fields=[],ws_errors=[],ws_ack=False,snapshot_rows=0,ws_invalid=0)
    try:
        async with websockets.connect(WS,open_timeout=10,close_timeout=2,ping_interval=None,max_queue=1024) as ws:
            hs=(time.perf_counter()-started)*1000
            # Ping outside measured receive interval.
            p=time.perf_counter(); rtt=None
            try:
                pong=await ws.ping(); await asyncio.wait_for(pong,3); rtt=(time.perf_counter()-p)*1000
            except asyncio.TimeoutError: pass
            for guid,t in guids.items():
                results[t].update(ws_handshake_ms=hs,ws_ping_rtt_ms=rtt)
                request=dict(opcode='AllTradesGetAndSubscribe',exchange='MOEX',code=t,instrumentGroup='TQBR',includeVirtualTrades=False,format='Simple',guid=guid,token=token)
                if preflight: request['depth']=20
                await ws.send(json.dumps(request))
            deadline=time.monotonic()+seconds; next_progress=time.monotonic()+15
            while time.monotonic()<deadline and pending:
                if time.monotonic()>=next_progress:
                    emit('WS PROGRESS', {t:len(results[t]['ws_rows']) for t in tickers}); next_progress=time.monotonic()+15
                try: msg=await asyncio.wait_for(ws.recv(),min(1,max(.001,deadline-time.monotonic())))
                except asyncio.TimeoutError: continue
                received=time.time_ns(); d=json.loads(msg); t=guids.get(d.get('guid') or d.get('requestGuid'))
                if t is None:
                    if d.get('httpCode',0)>=400: raise RuntimeError(f'ALOR subscription HTTP {d["httpCode"]}')
                    continue
                r=results[t]
                if 'httpCode' in d:
                    code=int(d['httpCode'])
                    if code==200: r['ws_ack']=True; r['ack_ns']=received; emit('WS ACK',t)
                    elif code>=400: r['ws_errors'].append(f'subscription HTTP {code}'); pending.discard(t); emit('WS ERROR',t,code)
                if 'data' not in d: continue
                data=d['data']; fields[t].update(data)
                try:
                    row=alor_row(data,t); existing=data.get('existing')
                    if not isinstance(existing,bool): raise ValueError('Missing existing boolean')
                    row.update(received_ns=received,existing=existing,broker_timestamp=data.get('timestamp'))
                except (KeyError,ValueError,TypeError,OverflowError) as exc:
                    r['ws_invalid']+=1
                    if r['ws_invalid']==1: emit('WS INVALID ROW',t,type(exc).__name__)
                    continue
                r['ws_rows'].append(row); r['snapshot_rows']+=int(existing)
                if len(r['ws_rows'])==1: emit('WS FIRST TRADE',t,'fields',sorted(data),'snapshot',existing)
                if preflight and len(r['ws_rows'])>=20: pending.discard(t)
            if not preflight:
                # Only a normally completed subscription has a usable end boundary.
                for t in pending: results[t]['ws_end_ns']=time.time_ns()
    except (Exception,asyncio.CancelledError) as exc:
        for t in tickers: results[t]['ws_errors'].append(type(exc).__name__)
        if isinstance(exc,asyncio.CancelledError): raise
    finally:
        for t in tickers:
            results[t]['ws_fields']=sorted(fields[t]); emit('WS DONE',t,len(results[t]['ws_rows']),'rows')

def rest_capture(cfg,ticker,day,stop,r,interval):
    provider=None
    try:
        from src.agents.executor.market_data import Tape
        provider=moex_provider(cfg); tape=Tape(provider,ticker); first=True
        while not stop.is_set():
            p=time.perf_counter()
            try:
                z=tape.read(day); received=time.time_ns(); duration=(time.perf_counter()-p)*1000
                if stop.is_set(): break
                if first:
                    r['rest_ready_ns']=received; r['rest_warmup_ms']=duration; first=False; emit('REST READY',ticker,'warmup',len(z),'rows',round(duration),'ms')
                else:
                    r['rest_polls'].append(duration)
                    if len(z):
                        rows=z.to_dict('records')
                        for row in rows: row['received_ns']=received
                        r['rest_rows'].extend(rows)
            except Exception as exc:
                r['rest_errors'].append(safe_error(exc)); emit('REST ERROR',ticker,safe_error(exc))
            stop.wait(max(.05,interval-(time.perf_counter()-p)))
    except Exception as exc: r['rest_errors'].append(safe_error(exc)); emit('REST ERROR',ticker,safe_error(exc))
    finally:
        if provider is not None: provider.close()

def live_report(r,day,lot,folder,ticker):
    ws=frame(r.pop('ws_rows')); rest=frame(r.pop('rest_rows')); 
    parquet(folder/f'{ticker}_alor_ws.parquet',ws,ticker); parquet(folder/f'{ticker}_moex_rest.parquet',rest,ticker)
    if 'existing' in ws: ws=ws[~ws.existing & ws.day.eq(day)]
    else: ws=empty()
    r['ws_live_rows']=len(ws); r['ws_age_ms']=stats((ws.received_ns-ws.t)/1e6) if len(ws) else {'n':0}
    r['rest_poll_ms']=stats(r.pop('rest_polls')); r['rest_age_ms']=stats((rest.received_ns-rest.t)/1e6) if len(rest) else {'n':0}
    r['rest_newest_trade_age_ms']=stats((rest.groupby('received_ns').t.max().index.to_numpy(dtype='int64')-rest.groupby('received_ns').t.max().to_numpy(dtype='int64'))/1e6) if len(rest) else {'n':0}
    start=max(r.get('rest_ready_ns',0),r.get('ack_ns',0)); end=r.get('ws_end_ns',0)
    r['rest_incremental_rows']=len(rest)
    r['clock_negative_ws_rows']=int((ws.received_ns<ws.t).sum()) if len(ws) else 0
    r['comparison_window_ns']=[start,end]
    if not start or not end or start>=end or not r.get('rest_ready_ns') or not r.get('ws_ack'):
        r['comparison_status']='INSUFFICIENT_COMMON_WINDOW'; return r
    a=ws[(ws.t>=start)&(ws.t<end)]; m=rest[(rest.t>=start)&(rest.t<end)]
    r['comparison'],z=compare(a,m,lot)
    if len(z):
        r['rest_minus_ws_receive_ms']=stats((z.received_ns_m-z.received_ns_a)/1e6)
        r['alor_matched_age_ms']=stats((z.received_ns_a-z.t_m)/1e6); r['moex_matched_age_ms']=stats((z.received_ns_m-z.t_m)/1e6)
    r['comparison_status']='MEASURED_WITH_ERRORS' if r['rest_errors'] or r['ws_errors'] or r['ws_invalid'] else 'MEASURED_NOT_CERTIFIED' if len(a) and len(m) else 'NO_TRADES_IN_COMMON_WINDOW'
    return r

async def run_live(cfg,token,args,folder,lots,preflight=False):
    day=datetime.now(MSK).date().isoformat(); stop=threading.Event(); threads=[]
    results={t:dict(rest_rows=[],rest_polls=[],rest_errors=[]) for t in args.tickers}
    if not preflight:
        for t in args.tickers:
            th=threading.Thread(target=rest_capture,args=(cfg,t,day,stop,results[t],args.poll),daemon=True); th.start(); threads.append(th)
    cancelled=False
    try:
        await ws_capture(token,args.tickers, min(args.seconds,30) if preflight else args.seconds,results,preflight)
        if not preflight and any(r.get('ws_end_ns') for r in results.values()): await asyncio.sleep(args.drain)
    except asyncio.CancelledError: cancelled=True
    finally:
        stop.set()
        for th in threads: th.join(timeout=.5)
        out={}
        for t,r in results.items():
            r['interrupted']=cancelled; r['rest_thread_alive_at_stop']=any(th.is_alive() for th in threads)
            snapshot={k:(list(v) if isinstance(v,list) else v) for k,v in r.items()}
            out[t]=live_report(snapshot,day,lots.get(t,1),folder,t)
        write_json(folder/'live_summary.json',out)
    if cancelled: raise KeyboardInterrupt
    return out

def read_cfg(root):
    f=root/'API.env'; cfg=dict(os.environ); cfg.update({k:v for k,v in dotenv_values(f,interpolate=False,encoding='utf-8-sig').items() if v is not None})
    # Export CA configuration to the existing MOEX helper only.
    for k in ('MOEX_CA_BUNDLE','REQUESTS_CA_BUNDLE','CURL_CA_BUNDLE'):
        if cfg.get(k): os.environ[k]=cfg[k]
    return cfg

def run_history(alor,cfg,args,folder,lots):
    today=datetime.now(MSK).date(); reports={}; completed=0
    days=args.dates or [(today-timedelta(days=i)).isoformat() for i in range(1,11)]
    for day in days:
        if day>=today.isoformat(): raise ValueError('Historical dates must be completed MSK days')
        day_reports={}; has_data=False
        for t in args.tickers:
            item={}; day_reports[t]=item
            try:
                a,meta=history(alor,t,day); item['alor_history']=meta
                if a.empty: item['status']='NO_ALOR_ROWS'; continue
                has_data=True; parquet(folder/f'{day}_{t}_alor.parquet',a,t)
                m,meta=moex_history(args.root,cfg,t,day); item['moex_history']=meta; parquet(folder/f'{day}_{t}_moex.parquet',m,t)
                item['comparison'],_=compare(a,m,lots.get(t,1)); item['status']='COMPARED' if len(m) else 'NO_MOEX_ROWS'
                # Raw, unchanged features; no fitted model or order placement.
                model=args.root/'models/mark_6'/t/f'{t}_strategy.json'
                if len(m) and model.is_file():
                    w=int(json.loads(model.read_text(encoding='utf-8'))['window_trades']); item['raw_feature_comparison']=features_compare(a,m,w)
            except Exception as exc:
                item['status']='ERROR'; item['error_type']=type(exc).__name__; item['error']=safe_error(exc); emit('HISTORY ERROR',t,day,safe_error(exc))
            finally: emit('HISTORY RESULT',t,day,item['status'])
        reports[day]=day_reports; write_json(folder/'history_summary.json',reports)
        if has_data: completed+=1
        if not args.dates and completed>=3: break
    return reports

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--tickers',nargs='+',default=['GAZP','ROSN']); p.add_argument('--mode',choices=['preflight','live','history','all'],default='all'); p.add_argument('--seconds',type=int,default=180); p.add_argument('--poll',type=float,default=2.); p.add_argument('--drain',type=int,default=20); p.add_argument('--dates',nargs='+'); args=p.parse_args()
    args.root=args.root.resolve(); args.tickers=list(dict.fromkeys(t.upper() for t in args.tickers))
    if not all(re.fullmatch(r'[A-Z0-9_]+',t) for t in args.tickers) or not 1<=args.seconds<=1200 or args.poll<1 or not 0<=args.drain<=60: p.error('Invalid ticker/duration/poll/drain')
    if args.dates: args.dates=[datetime.strptime(d,'%Y-%m-%d').date().isoformat() for d in args.dates]
    cfg=read_cfg(args.root); token=cfg.get('ALOR_REFRESH_TOKEN');
    if not token: p.error('Add ALOR_REFRESH_TOKEN to API.env')
    folder=args.root/'data/diagnostics/alor_probe'/datetime.now(MSK).strftime('%Y%m%d_%H%M%S_%f'); folder.mkdir(parents=True); emit('REPORT',folder)
    report=dict(mode=args.mode,tickers=args.tickers,clock_warning='Synchronize Windows clock; event age includes clock offset. Relative paired receive delta uses same local clock.',status='STARTED'); alor=Alor(token)
    try:
        access=alor.access(); lots={};
        # Preflight should not depend on MOEX network availability.
        if args.mode!='preflight':
            from src.agents.executor.market_data import lot_size
            for t in args.tickers:
                try: lots[t]=lot_size(t)
                except Exception: emit('LOT SIZE UNKNOWN',t)
        report['lot_sizes']=lots; report['status']='AUTH_OK'; write_json(folder/'summary.json',report)
        if args.mode in ('preflight','live','all'): report['live']=asyncio.run(run_live(cfg,access,args,folder,lots,args.mode=='preflight')); write_json(folder/'summary.json',report)
        if args.mode in ('history','all'): report['history']=run_history(alor,cfg,args,folder,lots)
        report['status']='FINISHED'
        if 'live' in report and not all(v['ws_ack'] and (v['ws_live_rows'] or v['snapshot_rows']) for v in report['live'].values()): report['status']='INCOMPLETE'
        if args.mode in ('live','all') and not all(v.get('comparison_status')=='MEASURED_NOT_CERTIFIED' and v.get('comparison',{}).get('common_ids',0)>0 for v in report.get('live',{}).values()): report['status']='INCOMPLETE'
        if 'history' in report:
            compared=sum(all(x.get('status')=='COMPARED' for x in d.values()) for d in report['history'].values()); report['history_compared_days_all_tickers']=compared
            if compared<(len(args.dates) if args.dates else 3): report['status']='INCOMPLETE'
    except KeyboardInterrupt: report['status']='INTERRUPTED'; emit('Interrupted; completed stage reports retained')
    except Exception as exc: report['status']='ERROR'; report['error_type']=type(exc).__name__; report['error']=safe_error(exc); emit('ERROR',safe_error(exc))
    finally:
        alor.session.close(); write_json(folder/'summary.json',report); emit('REPORT',folder/'summary.json')
    return 0 if report['status']=='FINISHED' else 1

if __name__=='__main__': raise SystemExit(main())
