"""Read-only ALOR TQBR stream for existing second-resolution Mark 6.6 models.
No broker order endpoints. On integrity or connection failure, require a new PAPER run.
"""
from __future__ import annotations
import asyncio
import json
import time
import uuid
from collections import deque
from threading import Condition, Event, Thread
from pathlib import Path
from datetime import date,timedelta
import math
import pandas as pd
from .features import NS, reference
from live.mark6_alor_probe import Alor, alor_row, read_cfg, WS, API, frame, history, parquet, write_json
from live.mark6_alor_verify import ntp_query, read_cache

GRACE_NS=500_000_000  # PAPER: additional reorder margin after exchange second boundary
DEPTH=4000  # one connection per ticker; do not exceed documented 5000 pending message limit
MAX_BUFFER=100_000

class AlorIntegrityError(RuntimeError): pass

class LateTradeError(AlorIntegrityError): pass

# PAPER only: authenticated server time is an approximate fallback, not an
# exchange-certified clock. A whole-second response is treated as truncated UTC.
HTTP_CLOCK_MAX_RTT_MS=200.
HTTP_CLOCK_MAX_WIDTH_MS=400.
HTTP_CLOCK_SAMPLES=16
HTTP_CLOCK_TOTAL_SECONDS=15.


def alor_clock_interval(root):
    """Estimate local minus ALOR UTC offset from bounded HTTPS round trips.

    No trade-arrival timestamps are used to estimate clock offset. The returned
    interval assumes the server returns floor(UTC seconds) sampled during GET.
    """
    token=read_cfg(Path(root)).get('ALOR_REFRESH_TOKEN')
    if not token:raise AlorIntegrityError('Clock fallback: missing ALOR_REFRESH_TOKEN in API.env')
    alor=Alor(token); bounds=[]; errors=[]
    try:
        access=alor.access()
        deadline=time.monotonic()+HTTP_CLOCK_TOTAL_SECONDS
        for i in range(HTTP_CLOCK_SAMPLES):
            if time.monotonic()>=deadline:break
            try:
                t0=time.time_ns(); m0=time.monotonic_ns()
                r=alor.session.get(API+'/md/v2/time',headers={'Authorization':'Bearer '+access,'Cache-Control':'no-cache'},timeout=(2,3),allow_redirects=False)
                t3=time.time_ns(); elapsed=time.monotonic_ns()-m0
                if abs(t3-t0-elapsed)>20_000_000:
                    raise AlorIntegrityError('Local clock changed during ALOR HTTPS time check; retry')
                if r.status_code in (401,403):raise AlorIntegrityError(f'ALOR HTTPS time authorization HTTP {r.status_code}')
                if r.status_code!=200:errors.append(f'HTTP {r.status_code}')
                elif elapsed<0 or elapsed>HTTP_CLOCK_MAX_RTT_MS*1e6:errors.append('high RTT')
                else:
                    sec=r.json()
                    if type(sec) is not int or abs(sec-t0//NS)>86400:errors.append('invalid server time')
                    else:bounds.append(((t0-(sec+1)*NS)/1e6,(t3-sec*NS)/1e6))
            except AlorIntegrityError:raise
            except Exception as exc:errors.append(type(exc).__name__)
            if bounds:
                lo=max(x[0] for x in bounds);hi=min(x[1] for x in bounds)
                if lo>hi:raise AlorIntegrityError('ALOR HTTPS clock samples inconsistent; synchronize Windows clock and retry')
                if len(bounds)>=5 and hi-lo<=100.:break
            if i+1<HTTP_CLOCK_SAMPLES:time.sleep(.137)
    except AlorIntegrityError:raise
    except Exception as exc:
        raise AlorIntegrityError('ALOR HTTPS clock check failed: '+type(exc).__name__) from None
    finally:alor.session.close()
    if len(bounds)<5:
        reasons=', '.join(sorted(set(errors))) or 'no usable response'
        raise AlorIntegrityError(f'ALOR HTTPS clock: {len(bounds)} valid samples; need 5 ({reasons})')
    if hi-lo>HTTP_CLOCK_MAX_WIDTH_MS:
        raise AlorIntegrityError(f'ALOR HTTPS clock uncertainty too large: interval {hi-lo:.0f} ms (max {HTTP_CLOCK_MAX_WIDTH_MS:.0f} ms)')
    return lo,hi,len(bounds)


def clock_metadata(clock):
    return dict(clock_offset_ms=clock.offset_ms,clock_source=getattr(clock,'source',None),
                clock_uncertainty_ms=getattr(clock,'uncertainty_ms',0.),
                clock_ntp_hosts=getattr(clock,'ntp_hosts',None),
                clock_https_samples=getattr(clock,'https_samples',0))


class PaperClock:
    """Bounded PAPER clock, independent of the trade stream. No fixed correction."""
    def __init__(self,root=None):
        start_wall=time.time_ns(); start_mono=time.monotonic_ns()
        rows=[]; self.ntp_hosts=[]; self.https_samples=0; failures=[]
        for host in ('time.windows.com','time.google.com'):
            good=[]
            for _ in range(2):
                try:
                    r=ntp_query(host)
                    if math.isfinite(r['rtt_ms']) and 0<=r['rtt_ms']<=200 and math.isfinite(r['local_minus_ntp_ms']):good.append(r)
                    else:failures.append(host+': invalid/high RTT')
                except (OSError,ValueError) as exc:failures.append(host+': '+type(exc).__name__)
            if good:
                rows.append(min(good,key=lambda r:r['rtt_ms'])); self.ntp_hosts.append(host)
        offsets=[r['local_minus_ntp_ms'] for r in rows]
        # Allow a small server/reference margin in addition to half network RTT.
        ntp_bounds=[(v-r['rtt_ms']/2-10.,v+r['rtt_ms']/2+10.) for v,r in zip(offsets,rows)]
        if len(rows)==2 and abs(offsets[0]-offsets[1])<=100.:
            self.source='NTP'; lo=min(x[0] for x in ntp_bounds);hi=max(x[1] for x in ntp_bounds)
            self.offset_ms=sum(offsets)/2
        else:
            # UDP port 123 may be blocked or rate-limited. Use the broker's
            # authenticated HTTP time endpoint rather than requiring two NTP hosts.
            if len(rows)==2:failures.append(f'NTP difference {abs(offsets[0]-offsets[1]):.0f} ms')
            try:
                lo,hi,self.https_samples=alor_clock_interval(root if root is not None else Path(__file__).resolve().parents[3])
            except AlorIntegrityError as exc:
                why='; '.join(dict.fromkeys(failures)) or 'no NTP consensus'
                raise AlorIntegrityError(f'NTP unavailable/inconsistent ({why}); HTTPS fallback failed: {exc}') from None
            self.source='ALOR_HTTPS'
            # One NTP sample can refine a compatible HTTPS interval. Conflicting
            # NTP hosts are not averaged. If several overlap but disagree with
            # each other, retain the independent HTTPS interval instead.
            compatible=[(max(lo,a),min(hi,b)) for a,b in ntp_bounds if max(lo,a)<=min(hi,b)]
            if compatible:
                nlo=max(x[0] for x in compatible);nhi=min(x[1] for x in compatible)
                if nlo<=nhi:lo,hi=nlo,nhi;self.source='NTP+ALOR_HTTPS'
            self.offset_ms=(lo+hi)/2
        self.samples=rows; self.offset_ns=round(self.offset_ms*1e6)
        self.uncertainty_ms=max(self.offset_ms-lo,hi-self.offset_ms)
        self.uncertainty_ns=math.ceil(self.uncertainty_ms*1e6)
        self.wall=time.time_ns(); self.mono=time.monotonic_ns()
        if abs((self.wall-start_wall)-(self.mono-start_mono))>100_000_000:
            raise AlorIntegrityError('Local clock changed during PAPER clock check; retry')
    def now(self):
        elapsed=time.monotonic_ns()-self.mono
        # No silent clock jumps during a run. Re-sync before starting another run.
        if abs(time.time_ns()-self.wall-elapsed)>250_000_000:
            raise AlorIntegrityError('Local clock changed during PAPER; restart with fresh clock check')
        return self.wall+elapsed-self.offset_ns


def model_rows(rows):
    """Project high precision trade time to training seconds; exact int64 IDs retained."""
    z=frame(rows)
    if z.empty: return z
    z=z.copy()
    for col in ('broker_timestamp','received_ns','received_wall_ns'):
        if col in z:z[col]=pd.array([r.get(col) for r in rows],dtype='Int64')
    z['exchange_ns']=z.t.astype('int64'); z['t']=z.exchange_ns//NS*NS
    return z.sort_values(['t','tradeno'],kind='stable').reset_index(drop=True)


class SecondBuffer:
    """Bounded resequencing by (floor(second), TRADENO). Never rewrite released rows."""
    def __init__(self,day,grace_ns=GRACE_NS):
        self.day=day; self.grace_ns=grace_ns; self.pending={}; self.seen={}; self.closed_before=None; self.last=None; self.anchor=None; self.last_exchange_ns=None; self.duplicates=0; self.late_trade=None; self.last_release_ns=None
    def add(self,r):
        if r['day']!=self.day: raise AlorIntegrityError('ALOR MSK day changed; restart PAPER for new day')
        ident=int(r['tradeno']); key=(int(r['t']),float(r['price']),int(r['quantity']),int(r['s']))
        if ident in self.seen:
            if self.seen[ident]!=key: raise AlorIntegrityError('Conflicting ALOR trade ID')
            self.duplicates+=1; return
        sec=key[0]//NS*NS
        if self.closed_before is not None and sec<self.closed_before:
            self.late_trade=dict(tradeno=ident,exchange_ns=key[0],received_ns=r.get('received_ns'),received_wall_ns=r.get('received_wall_ns'),price=key[1],quantity=key[2],side=key[3],released_before_ns=self.closed_before,release_cutoff_ns=self.last_release_ns,wire_age_ms=None if r.get('received_ns') is None else (r['received_ns']-key[0])/1e6,grace_ms=self.grace_ns/1e6)
            raise LateTradeError(f'Late ALOR trade: ID {ident}, second {sec}, released before {self.closed_before}; restart required (see late_trade journal)')
        if len(self.pending)>=MAX_BUFFER: raise AlorIntegrityError('ALOR resequencing buffer overflow')
        self.seen[ident]=key; self.pending[ident]=r
    def release(self,now):
        before=(now-self.grace_ns)//NS*NS
        selected=[r for r in self.pending.values() if r['t']<before]
        if not selected:return frame([])
        z=model_rows(selected)
        if self.last is not None and (int(z.t.iloc[0]),int(z.tradeno.iloc[0]))<=self.last:
            raise AlorIntegrityError('ALOR released order moved backwards')
        for r in selected: del self.pending[r['tradeno']]
        row=z.iloc[-1]; self.anchor=(int(row.t),int(row.tradeno),float(row.price),float(row.quantity),int(row.s));self.last=self.anchor[:2]
        self.last_exchange_ns=int(row.exchange_ns); self.closed_before=int(z.t.iloc[-1])+NS; self.last_release_ns=int(now)
        return z


class AlorTape:
    """WS receiver independent of model/Streamlit. Snapshot + causal warm-up.
    Mid-session warm-up is bounded, not full-session replay; this is PAPER only.
    """
    def __init__(self,root,ticker,day,clock,window,stop_event):
        self.ticker=ticker;self.day=day;self.clock=clock;self.window=window;self.stop_event=stop_event
        self.stop_local=Event(); self.cv=Condition(); self.queue=deque(); self.error=None;self.ack=False;self.first_live=False;self.thread=None
        self.buffer=SecondBuffer(day);self.initialized=False;self.last=None;self.anchor=None;self.last_exchange_ns=None
        self.ws_live=0;self.snapshot_rows=0;self.last_wire_age_ms=None;self.latest_live_ns=None;self.latest_live_received_ns=None;self.subscribed_ns=None;self.first_live_mono=None
        self.processed_exchange_ns=None;self.last_batch_queue_ms=None;self.warm_rows=0;self.warm_span_seconds=0.; self.warm_first=None;self.warm_last=None
        refresh=read_cfg(Path(root)).get('ALOR_REFRESH_TOKEN')
        if not refresh:raise AlorIntegrityError('Missing ALOR_REFRESH_TOKEN in API.env')
        self.alor=Alor(refresh)
        self.alor.stop_event=self.stop_event
        self.recovery_rows=None;self.recovery_cutover=None;self.recoveries=0
    def lot_size(self):
        url=f'{API}/md/v2/Securities/MOEX/{self.ticker}';params={'instrumentGroup':'TQBR','format':'Simple'}
        r=self.alor.get(url,params,timeout=(8,15)) if hasattr(self.alor,'get') else self.alor.session.get(url,params=params,headers={'Authorization':'Bearer '+self.alor.access()},timeout=(8,15),allow_redirects=False)
        if r.status_code!=200:raise AlorIntegrityError(f'ALOR instrument reference HTTP {r.status_code}')
        d=r.json()
        if not isinstance(d,dict) or d.get('symbol')!=self.ticker or d.get('exchange')!='MOEX' or d.get('board')!='TQBR':raise AlorIntegrityError('ALOR instrument reference mismatch (expected MOEX/TQBR)')
        size=float(d['lotsize'])
        if not math.isfinite(size) or size<1 or size!=int(size):raise AlorIntegrityError('Invalid ALOR lot size')
        return int(size)
    def start(self):
        self.thread=Thread(target=self._receive,name='alor-ws-'+self.ticker,daemon=True);self.thread.start()
    def _stopping(self):return self.stop_local.is_set() or self.stop_event.is_set()
    def _receive(self):
        try: asyncio.run(self._ws())
        except Exception as exc:
            # Never include access/refresh tokens, server response bodies or request URLs.
            msg=str(exc) if isinstance(exc,AlorIntegrityError) else type(exc).__name__
            with self.cv:self.error=msg;self.cv.notify_all()
        finally:
            self.alor.session.close()
            with self.cv:self.cv.notify_all()
    async def _ws(self):
        import websockets
        token=await asyncio.to_thread(self.alor.access)
        guid=str(uuid.uuid4())
        async with websockets.connect(WS,open_timeout=10,close_timeout=2,ping_interval=20,ping_timeout=10,max_queue=1024) as ws:
            self.subscribed_ns=self.clock.now()
            await ws.send(json.dumps(dict(opcode='AllTradesGetAndSubscribe',exchange='MOEX',code=self.ticker,instrumentGroup='TQBR',depth=DEPTH,includeVirtualTrades=False,format='Simple',guid=guid,token=token)))
            ack_deadline=time.monotonic()+15
            while not self._stopping():
                if not self.ack and time.monotonic()>ack_deadline:raise AlorIntegrityError('ALOR subscription ACK timeout')
                try: msg=await asyncio.wait_for(ws.recv(),.5)
                except asyncio.TimeoutError:continue
                receive_wall=time.time_ns(); received=self.clock.now(); d=json.loads(msg)
                if d.get('guid')!=guid and d.get('requestGuid')!=guid:
                    if int(d.get('httpCode',0))>=400: raise AlorIntegrityError('ALOR subscription HTTP '+str(int(d['httpCode'])))
                    continue
                if 'httpCode' in d:
                    code=int(d['httpCode'])
                    if code>=400:raise AlorIntegrityError('ALOR subscription HTTP '+str(code))
                    if code==200:
                        with self.cv:self.ack=True;self.cv.notify_all()
                if 'data' not in d:continue
                data=d['data']; row=alor_row(data,self.ticker)
                if not isinstance(data.get('existing'),bool):raise AlorIntegrityError('ALOR existing field missing')
                # During bootstrap ALOR may mark older depth messages existing=false.
                live=not data['existing'] and row['t']>=self.subscribed_ns+getattr(self.clock,'uncertainty_ns',0)+250_000_000
                if row['t']>received+getattr(self.clock,'uncertainty_ns',0)+250_000_000:raise AlorIntegrityError('ALOR event time in future; check clock')
                # A snapshot can include previous session. Ignore only clearly historical rows before arming.
                if row['day']!=self.day:
                    if self.initialized or live:raise AlorIntegrityError('ALOR day changed; restart PAPER')
                    continue
                if data.get('timestamp') is not None and type(data['timestamp']) is not int:raise AlorIntegrityError('Unexpected ALOR timestamp type')
                row.update(received_ns=received,received_wall_ns=receive_wall,existing=data['existing'],is_live=live,broker_timestamp=data.get('timestamp'))
                with self.cv:
                    if len(self.queue)>=MAX_BUFFER:raise AlorIntegrityError('ALOR receiver queue overflow')
                    self.queue.append(row)
                    if live:
                        self.ws_live+=1; self.first_live=True;self.first_live_mono=self.first_live_mono or time.monotonic();self.latest_live_ns=max(self.latest_live_ns or 0,row['t']);self.latest_live_received_ns=received;self.last_wire_age_ms=(received-row['t'])/1e6
                    else:self.snapshot_rows+=1
                    self.cv.notify_all()
            # context closes websocket on stop
    def read(self,day):
        if day!=self.day:raise AlorIntegrityError('New MSK day: stop and restart ALOR PAPER')
        if self.thread is None:self.start()
        with self.cv:
            if not self.queue and not self.error and not self._stopping(): self.cv.wait(.1)
            if self.error:raise AlorIntegrityError(self.error)
            # Freeze the release watermark BEFORE draining the queue under the same lock.
            # New arrivals during add()/sort() cannot move the watermark forward.
            cutoff=self.clock.now()-getattr(self.clock,'uncertainty_ns',0)
            rows=list(self.queue);self.queue.clear(); ack=self.ack; live=self.first_live
        if self._stopping():return frame([])
        try:
            for r in rows:self.buffer.add(r)
        except LateTradeError:
            # Preserve the WHOLE drained batch, including rows after the offender.
            self.recovery_rows=rows
            raise
        # Do not release anything until initial snapshot is followed by actual live data and ACK.
        if not self.initialized:
            if not ack or not live or time.monotonic()-self.first_live_mono<1.:return frame([])
            self.initialized=True
        z=self.buffer.release(cutoff)
        self.anchor=self.buffer.anchor;self.last=self.buffer.last;self.last_exchange_ns=self.buffer.last_exchange_ns
        if len(z):
            self.processed_exchange_ns=int(z.exchange_ns.max())
            if 'is_live' in z and 'received_ns' in z:
                live_rows=z[z.is_live]
                if len(live_rows):self.last_batch_queue_ms=(self.clock.now()-int(live_rows.received_ns.min()))/1e6
            self.warm_rows+=len(z);self.warm_first=int(z.t.iloc[0]) if self.warm_first is None else self.warm_first;self.warm_last=int(z.t.iloc[-1]);self.warm_span_seconds=(self.warm_last-self.warm_first)/NS
        return z
    def recover_late(self):
        """Rebuild the observed tape only after a true late event. Never replay fills.
        Requires continuous healthy connection. Cannot prove completeness of a gap.
        Worker may call only with a flat PAPER book; bounded attempts per run.
        """
        if self.recovery_rows is None or self.recoveries>=3:
            raise AlorIntegrityError('ALOR late recovery unavailable/exhausted')
        with self.cv:
            if self.error or self._stopping() or not self.ack or self.thread is None or not self.thread.is_alive():
                raise AlorIntegrityError('ALOR recovery requires continuous healthy acknowledged stream')
            cutoff=self.clock.now()-getattr(self.clock,'uncertainty_ns',0)
            arrivals=list(self.queue);self.queue.clear()
        # The prior canonical keys are exact native timestamps, not floored values.
        # Receipt fields of already journaled rows are not invented on replay.
        records={i:dict(day=self.day,tradeno=i,t=k[0],price=k[1],quantity=k[2],s=k[3],existing=True,is_live=False,received_ns=None,received_wall_ns=None,broker_timestamp=None) for i,k in self.buffer.seen.items()}
        for r in list(self.buffer.pending.values())+self.recovery_rows+arrivals:
            i=int(r['tradeno']);old=records.get(i)
            if r['day']!=self.day:raise AlorIntegrityError('ALOR day changed during recovery')
            if old is not None and tuple(old[k] for k in ('t','price','quantity','s'))!=tuple(r[k] for k in ('t','price','quantity','s')):
                raise AlorIntegrityError('Conflicting ALOR trade ID during recovery')
            records[i]=r
        # Avoid applying MAX_BUFFER to the entire day's already received history;
        # use bounded pending buffer only for as-yet-unsealed rows.
        b=SecondBuffer(self.day,self.buffer.grace_ns)
        before=(cutoff-b.grace_ns)//NS*NS
        sealed=[]
        for r in records.values():
            if r['t']<before:
                i=int(r['tradeno']);b.seen[i]=(int(r['t']),float(r['price']),int(r['quantity']),int(r['s']));sealed.append(r)
            else:b.add(r)
        z=model_rows(sealed)
        if len(z):
            r=z.iloc[-1];b.anchor=(int(r.t),int(r.tradeno),float(r.price),float(r.quantity),int(r.s));b.last=b.anchor[:2];b.closed_before=int(r.t)+NS;b.last_exchange_ns=int(r.exchange_ns);b.last_release_ns=cutoff
        self.buffer=b;self.recovery_rows=None;self.recoveries+=1;self.recovery_cutover=self.clock.now()
        self.last=b.last;self.anchor=b.anchor;self.last_exchange_ns=b.last_exchange_ns;self.processed_exchange_ns=int(z.exchange_ns.max()) if len(z) else None
        self.warm_rows=len(z);self.warm_first=int(z.t.iloc[0]) if len(z) else None;self.warm_last=int(z.t.iloc[-1]) if len(z) else None
        self.warm_span_seconds=(self.warm_last-self.warm_first)/NS if len(z) else 0.
        return z
    def warm_ready(self):
        return (self.recovery_cutover is None or (self.latest_live_ns is not None and self.latest_live_ns>self.recovery_cutover)) and self.initialized and self.warm_rows>=2*self.window+1 and self.warm_span_seconds>=300 and self.latest_live_ns is not None and 0<=self.clock.now()+getattr(self.clock,'uncertainty_ns',0)-self.latest_live_ns<=5*NS
    def telemetry(self):
        now=self.clock.now()
        with self.cv:
            latest=self.latest_live_ns;received=self.latest_live_received_ns;queued=len(self.queue)
            wire=self.last_wire_age_ms;live=self.ws_live;snapshot=self.snapshot_rows
        processed=self.processed_exchange_ns
        return dict(data_source='ALOR_WS',**clock_metadata(self.clock),wire_age_ms=wire,alor_ws_live=live,alor_snapshot_rows=snapshot,alor_duplicates=self.buffer.duplicates,alor_recoveries=self.recoveries,alor_warm_rows=self.warm_rows,alor_warm_span_seconds=self.warm_span_seconds,alor_timestamp_mode='floor_second',alor_group_grace_ms=self.buffer.grace_ns/1e6,
                    alor_last_trade_age_seconds=None if latest is None else (now-latest)/NS,
                    alor_last_receive_age_seconds=None if received is None else (now-received)/NS,
                    alor_backlog_seconds=None if latest is None or processed is None else max(0,latest-processed)/NS,
                    alor_queued_trades=queued,alor_pending_trades=len(self.buffer.pending),alor_batch_queue_ms=self.last_batch_queue_ms)
    def healthy(self):
        with self.cv:return self.error is None and not self._stopping() and self.thread is not None and self.thread.is_alive()
    def close(self):
        self.stop_local.set()
        with self.cv:self.cv.notify_all()
        if self.thread:self.thread.join(timeout=3)
        else:self.alor.session.close()


def completed_history(root,ticker,today,alor,stop_event,progress=None):
    """Last five usable completed MSK dates; fetch only missing certified ALOR history.
    Raw cache separate from training files. Historical endpoint is never polled live.
    """
    root=Path(root);cache=root/'data/cache/alor_history'/ticker;cache.mkdir(parents=True,exist_ok=True)
    bases=[root/'data/diagnostics/alor_probe',root/'data/diagnostics/alor_verify',root/'data/alor_probe',root/'data/alor_verify',root/'data']
    def from_cache(day):
        name=f'{day}_{ticker}_alor.parquet'; target=cache/name; meta_path=target.with_suffix('.json')
        candidates=[]
        if target.is_file() and meta_path.is_file():
            try:candidates.append((target,json.loads(meta_path.read_text(encoding='utf-8'))))
            except (OSError,ValueError):pass
        for base in bases:
            for path in sorted(base.glob('20*/'+name),reverse=True):
                try:
                    report=json.loads((path.parent/'history_summary.json').read_text(encoding='utf-8-sig'))
                    report=report.get('days',report);meta=report[day][ticker]['alor_history'];candidates.append((path,meta))
                except (OSError,KeyError,ValueError,TypeError):continue
        for path,meta in candidates:
            try:
                if meta.get('pages_complete') is not True:continue
                z=read_cache(path,ticker,day)
                if len(z)!=int(meta['total'])-int(meta.get('outside_msk_day',0)):continue
                return z
            except (OSError,KeyError,ValueError,TypeError,ImportError):continue
        return None
    refs=[];dates=[]
    for i in range(1,16):
        if stop_event.is_set():raise AlorIntegrityError('PAPER stopped during historical warmup')
        day=(date.fromisoformat(today)-timedelta(days=i)).isoformat()
        if progress:progress(day,len(dates))
        z=from_cache(day)
        if z is None:
            z,meta=history(alor,ticker,day)
            if len(z):
                target=cache/f'{day}_{ticker}_alor.parquet';temp=target.with_name(target.stem+'.'+uuid.uuid4().hex+'.parquet');parquet(temp,z,ticker)
                if temp.is_file():
                    temp.replace(target);write_json(target.with_suffix('.json'),meta)
                elif temp.with_suffix('.csv').is_file():temp.with_suffix('.csv').unlink()
        if z.empty:continue
        model=model_rows(z.to_dict('records'))
        ref=reference(model)
        if not ref.empty:refs.append(ref);dates.append(day)
        if len(refs)==5:return refs[::-1],dates[::-1]
    raise AlorIntegrityError(f'{ticker}: fewer than five usable completed ALOR dates')
