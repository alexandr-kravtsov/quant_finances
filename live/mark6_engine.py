"""Independent multi-ticker paper worker. No broker POST from this module.
UI reads small immutable snapshots; provider/model calls are worker-only.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import deque
from pathlib import Path
from threading import Thread, Event, RLock
import time, json, uuid, math
import traceback
import sys
import pandas as pd
from src.agents.executor.bundle import Bundle
from src.agents.executor.market_data import Tape, TapeNotReady, warm_history, lot_size
from src.agents.executor.strategy import Strategy
from src.agents.executor.sizing import allocate, PaperPosition
from src.agents.executor.features import NS
from live.mark6_history import History, session_stats

MSK=ZoneInfo('Europe/Moscow')

def now_ns():return time.time_ns()

def stamp(ns):return pd.Timestamp(ns,unit='ns',tz='UTC').tz_convert('Europe/Moscow')

# Only a PAPER delivery-age experiment; the research event-time wait remains 5s.
PAPER_AGE_LIMITS=(5.,30.)

def paper_age_limit(value):
    value=float(value)
    if not math.isfinite(value) or value not in PAPER_AGE_LIMITS:
        raise ValueError('Paper signal age must be 5 or 30 seconds')
    return value

def paper_fresh(now,signal_ns,price_ns,limit):
    """Never accept a future signal/quote or a stale last-trade proxy."""
    return price_ns is not None and 0<=now-signal_ns<=limit*NS and 0<=now-price_ns<=limit*NS

def paper_fresh_bounded(now,signal_ns,price_ns,limit,uncertainty_ns=0):
    """Check both ends of UTC uncertainty; never relax the 5 s PAPER limit."""
    return (paper_fresh(now+uncertainty_ns,signal_ns,price_ns,limit)
            and now-uncertainty_ns>=max(signal_ns,price_ns))

def cutoff_price_valid(now,price_ns,cutoff_ns,uncertainty_ns=0):
    """A PAPER close uses an actually observed post-cutoff fresh last-trade proxy."""
    return price_ns is not None and price_ns>=cutoff_ns and paper_fresh_bounded(now,price_ns,price_ns,5.,uncertainty_ns)

def side_of(value):return int(value>1e-12)-int(value< -1e-12)


class Worker:
    def __init__(self,root,ticker,path,capital,poll=2.,paper_max_age=5.,source="moex",clock_provider=None):
        if source not in ('moex','alor'):raise ValueError('Unknown market data source')
        if source=='alor' and float(paper_max_age)!=5.:raise ValueError('ALOR PAPER uses strict 5 s signal age')
        self.source=source;self.clock=None;self.clock_provider=clock_provider
        self.root=Path(root); self.ticker=ticker; self.path=path; self.capital=capital; self.poll=min(poll,.10) if source=="alor" else poll; self.paper_max_age=paper_age_limit(paper_max_age)
        self.stop_event=Event(); self.lock=RLock(); self.paused=False; self.cutover=self.now_ns(); self.thread=None
        self.view={'data_source':"ALOR_WS" if source=="alor" else "MOEX_REST",'ticker':ticker,'capital':capital,'equity':capital,'state':'WARMING','lots':0,'price':None,'target':0.,'error':None,'chart':[],'fills':[]}
        self.chart=deque(maxlen=1500); self.last_forecast=None; self.session_id=uuid.uuid4().hex; self.logpath=self.root/'data/live_state/mark6'/self.session_id/f'{ticker}.jsonl'; self.logpath.parent.mkdir(parents=True,exist_ok=True)
        self.retry_streak=0; self.journaled=0; self.history=History(self.logpath); self.publish(logpath=str(self.logpath),session_id=self.session_id,execution_status="WARMING",signal_age=None,stale_count=0,eligible_count=0,paper_max_age=self.paper_max_age,reference_fills=0,reference_episodes=0,superseded_count=0,stale_action_count=0,events_count=0,no_change_count=0,retry_count=0,live_decisions=0)
    def now_ns(self):return self.clock.now() if self.clock is not None else now_ns()
    def msk_now(self):return stamp(self.now_ns()).to_pydatetime() if self.clock is not None else datetime.now(MSK)
    def push(self,strategy,z,armed=False,cutover=0):
        if self.source=='alor':return strategy.push_complete(z,armed,cutover)
        return strategy.push(z,armed,cutover)
    def log_tape(self,z,received_ns,**context):
        if self.source=='alor':
            context['complete_groups']=True
            if len(z):
                cols=['tradeno','exchange_ns','received_ns','received_wall_ns','existing','is_live','broker_timestamp']
                context['precise_columns']=cols;context['precise_rows']=list(z.reindex(columns=cols).itertuples(index=False,name=None))
        self.history.tape(z,received_ns,**context)
    def start(self):
        self.thread=Thread(target=self.run,name=f'mark6-{self.ticker}',daemon=True); self.thread.start()
    def stop(self):self.stop_event.set()
    def pause(self,paused):
        with self.lock:self.paused=paused; self.cutover=self.now_ns()
    def snapshot(self):
        with self.lock:return dict(self.view,paused=self.paused)
    def publish(self,**kwargs):
        with self.lock:self.view={**self.view,**kwargs}
    def chart_update(self,z):
        if z.empty:return
        c=z.copy(); c['minute']=c.t//(60*NS)*60*NS
        for row in c.groupby('minute',sort=True).price.last().items():
            item=(str(stamp(row[0])),float(row[1]))
            if self.chart and self.chart[-1][0]==item[0]:self.chart[-1]=item
            else:self.chart.append(item)
    def journal(self,item):
        self.history.write(item)
    def flush_fills(self,book,**context):
        for fill in book.fills[self.journaled:]:
            self.journal({'kind':'paper_fill',**fill,**context})
            self.journaled+=1
    def tape_retry(self,tape,day,initial=False):
        """Retry only explicitly transient no-progress responses. No orders,
        no partial strategy updates, no advancing the tape watermark."""
        while not self.stop_event.is_set():
            try:
                raw=tape.read(day)
                self.retry_streak=0
                return raw
            except TapeNotReady as exc:
                lag=None if tape.last is None else (self.now_ns()-tape.last[0])/NS
                count=self.view.get('retry_count',0)+1
                self.retry_streak+=1
                self.publish(state='WAITING_TAPE' if initial else 'DEGRADED',execution_status='TAPE_RETRY',error=str(exc),lag=lag,retry_count=count)
                self.journal(dict(kind='tape_retry',day=day,observed_ns=self.now_ns(),reason=str(exc),anchor=tape.anchor,retry_count=count))
                # During bootstrap repeat the request, during regular operation
                # return to the outer loop so pause/cutoff/day are re-evaluated.
                if not initial:return None
                if self.msk_now().date().isoformat()!=day:
                    raise RuntimeError('Trading day changed during initial tape load; restart')
                self.stop_event.wait(min(10.,self.poll*2**min(self.retry_streak-1,4)))
        return None

    def run(self):
        provider=None; book=None; recovery_epochs=0
        try:
            b=Bundle(self.path); m=b.meta
            if self.source=='alor':
                from src.agents.executor.alor_tape import AlorTape,PaperClock,clock_metadata,LateTradeError
                self.publish(execution_status="CLOCK_CHECK")
                self.clock=self.clock_provider() if self.clock_provider is not None else PaperClock(self.root)
                self.publish(**clock_metadata(self.clock))
                if self.stop_event.is_set():self.publish(state="STOPPED",execution_status="STOPPED");return
            else:
                from src.data.providers.algopack_provider import AlgoPackProvider
                provider=AlgoPackProvider(mock=False,verify_ssl=True)
            today=self.msk_now().date().isoformat()
            if self.source=='alor':
                from src.agents.executor.alor_tape import completed_history
                tape=AlorTape(self.root,self.ticker,today,self.clock,b.w,self.stop_event);provider=tape
                def retry(reason,attempt,delay):
                    count=self.snapshot().get('retry_count',0)+1
                    self.publish(execution_status='HISTORY_RETRY',retry_count=count,error=None)
                    self.journal(dict(kind='http_retry',reason=reason,attempt=attempt,delay_seconds=delay,observed_ns=self.now_ns()))
                if tape.alor is not None:tape.alor.on_retry=retry
                lot=tape.lot_size()
                hist,dates=completed_history(self.root,self.ticker,today,tape.alor,self.stop_event,lambda day,n:self.publish(execution_status='WARMING',history_loading_date=day,history_loaded_days=n))
            else:
                lot=lot_size(self.ticker);hist,dates=warm_history(self.root,self.ticker,today);tape=Tape(provider,self.ticker)
            book=PaperPosition(self.capital,lot,m['research_roundtrip_bps']/20000.)
            strategy=Strategy(b,hist,self.capital)
            self.journal(dict(kind="session_start",ticker=self.ticker,day=today,capital=self.capital,lot_size=lot,model=m,paper_max_age_seconds=self.paper_max_age,paper_price_source="ALOR_SEALED_LAST_TRADE_PROXY" if self.source=="alor" else "MOEX_LAST_TRADE_PROXY",data_source=self.source,model_timestamp_mode="floor_second" if self.source=="alor" else "native",warmup_mode="bounded_snapshot_then_live" if self.source=="alor" else "session",**(clock_metadata(self.clock) if self.clock else {"clock_offset_ms":None}),history_dates=dates,history_refs=[json.loads(h.to_json(orient="split",double_precision=15)) for h in hist]))
            raw=self.tape_retry(tape,today,initial=True)
            if raw is None:self.publish(state='STOPPED');return
            self.log_tape(raw,self.now_ns(),armed=False,cutover_ns=0); self.push(strategy,raw,False); self.chart_update(raw)
            if len(raw):book.price=float(raw.price.iloc[-1])
            with self.lock:self.cutover=self.now_ns()
            self.publish(state='WARMING' if self.source=='alor' else 'READY_PAPER',lot_size=lot,run_id=m['run_id'],window=b.w,horizon=b.h,policy=m['policy'],history_dates=dates,history_loading_date=None,history_loaded_days=len(dates),error=None)
            prev_day=today; baseline=book.equity(); fill_start=0; fee_start=0.; stale_count=0; eligible_count=0; status="WAITING_NEW_SIGNAL"; signal_age=None
            events_count=superseded_count=stale_action_count=no_change_count=0; warm_decisions=strategy.decisions; warmed=self.source!='alor'; last_idle_publish=0.; batch_compute_ms=None; entry_wait=None; entry_to_check=None
            while not self.stop_event.is_set():
                start=time.monotonic(); dt=self.msk_now(); today=dt.date().isoformat(); cutoff=dt.hour>=23
                if today!=prev_day:
                    if self.source=='alor' or book.lots:raise RuntimeError('New MSK day; restart PAPER; any unclosed position remains unresolved')
                    # No decisions from today's startup/backfill.
                    self.flush_fills(book)
                    self.journal(dict(kind="day_end",day=prev_day,**session_stats(book,baseline,fill_start,fee_start)))
                    baseline=book.equity(); fill_start=len(book.fills); fee_start=book.fees; stale_count=0; eligible_count=0; status="WAITING_NEW_SIGNAL"; signal_age=None; self.last_forecast=None
                    events_count=superseded_count=stale_action_count=no_change_count=0
                    self.journal(dict(kind="day_start",day=today,baseline=baseline))
                    raw=self.tape_retry(tape,today,initial=True)
                    if raw is None:break
                    self.log_tape(raw,self.now_ns(),armed=False,cutover_ns=0); self.push(strategy,raw,False); self.chart.clear(); self.chart_update(raw); prev_day=today; warm_decisions=strategy.decisions
                    book.price=float(raw.price.iloc[-1]) if len(raw) else None
                    with self.lock:self.cutover=self.now_ns()
                else:
                    try:raw=self.tape_retry(tape,today)
                    except Exception as exc:
                        if self.source!='alor' or not isinstance(exc,LateTradeError):raise
                        # Never erase or retroactively fill an open PAPER position.
                        if book.lots:raise
                        self.publish(state='RECOVERING',execution_status='RECOVERING',error=None)
                        self.journal(dict(kind='late_trade',**tape.buffer.late_trade))
                        recovery_epochs+=1
                        self.journal(dict(kind='recovery_start',epoch=recovery_epochs,observed_ns=self.now_ns(),reference_fills=strategy.reference.fills,reference_episodes=strategy.reference.episodes,reference_equity=strategy.reference.equity,reference_segment_invalidated=True,position_lots=book.lots))
                        replay=tape.recover_late()
                        strategy=Strategy(b,hist,self.capital)
                        self.log_tape(replay,self.now_ns(),armed=False,cutover_ns=0,recovery_epoch=recovery_epochs,recovery_replay=True)
                        self.push(strategy,replay,False);self.chart.clear();self.chart_update(replay)
                        if len(replay):book.price=float(replay.price.iloc[-1])
                        self.last_forecast=None;warmed=False;warm_decisions=strategy.decisions;signal_age=None;entry_wait=entry_to_check=None;status='RECOVERING'
                        with self.lock:self.cutover=self.now_ns()
                        self.journal(dict(kind='recovery_end',epoch=recovery_epochs,observed_ns=self.now_ns(),cutover_ns=self.cutover,raw_rows=len(replay),coverage='OBSERVED_STREAM_ONLY'))
                        continue
                    if raw is None:
                        if self.stop_event.is_set():break
                        # Keep the existing PAPER position visible; do not close
                        # or trade from a failed/incomplete data request.
                        self.stop_event.wait(max(.05,min(10.,self.poll*2**min(self.retry_streak-1,4))-(time.monotonic()-start)))
                        continue
                    received_ns=self.now_ns(); self.chart_update(raw)
                    with self.lock:armed=warmed and not self.paused and not cutoff; boundary=self.cutover
                    self.log_tape(raw,received_ns,armed=armed,cutover_ns=boundary,recovery_epoch=recovery_epochs)
                    compute_start=time.perf_counter_ns()
                    events=self.push(strategy,raw,armed,boundary)
                    if len(raw):batch_compute_ms=(time.perf_counter_ns()-compute_start)/1e6
                    if not warmed:
                        warm_decisions=strategy.decisions
                        if tape.warm_ready():
                            warmed=True
                            with self.lock:self.cutover=self.now_ns()
                            self.journal(dict(kind='alor_warmup_complete',observed_ns=self.now_ns(),**tape.telemetry()))
                            status='WAITING_NEW_SIGNAL'
                        else:status='WARMING' 
                    if len(raw):book.price=float(raw.price.iloc[-1])
                    if events:
                        f,entry_t,p,target=events[-1]; self.last_forecast=f
                        events_count+=len(events); superseded_count+=len(events)-1
                        # Reference follows historical next trade. Paper uses latest observed trade,
                        # never replays multiple past orders. Even this is only an execution proxy.
                        now=self.now_ns(); signal_age=(now-f.ts)/NS; entry_wait=(int(entry_t)-int(f.ts))/NS; entry_to_check=(now-int(entry_t))/NS
                        price_ns=tape.last_exchange_ns if self.source=='alor' else int(tape.last[0]) if tape.last is not None else None
                        uncertainty=getattr(self.clock,'uncertainty_ns',0)
                        fresh=paper_fresh_bounded(now,int(f.ts),price_ns,self.paper_max_age,uncertainty)
                        strict_fresh=paper_fresh_bounded(now,int(f.ts),price_ns,float(m['max_entry_wait_seconds']),uncertainty)
                        wanted_change=side_of(target)!=side_of(book.lots)
                        with self.lock:
                            valid=fresh and (self.source!='alor' or tape.healthy()) and not self.paused and not self.stop_event.is_set() and self.cutover==boundary and self.msk_now().hour<23
                            before=len(book.fills)
                            if valid and book.price is not None:book.apply(target,book.price,stamp(now))
                            if not fresh: status="STALE_SIGNAL"; stale_count+=1; stale_action_count+=int(wanted_change)
                            elif not valid: status="NOT_ARMED"
                            elif book.price is None: status="NO_PRICE"
                            else:
                                eligible_count+=1
                                status="FILLED" if len(book.fills)>before else ("INSUFFICIENT_CAPITAL" if not book.lots and abs(target)>1e-12 else "NO_POSITION_CHANGE")
                                no_change_count+=int(status=="NO_POSITION_CHANGE")
                        self.flush_fills(book,signal_ts_ns=int(f.ts),signal_age_seconds=signal_age,model_target=float(target),paper_max_age_seconds=self.paper_max_age,strict_fresh=strict_fresh,price_age_seconds=None if price_ns is None else (now-price_ns)/NS)
                        for event_idx,(ff,ee,pp,tt) in enumerate(events):
                            self.journal(dict(kind='decision',ts=str(stamp(ff.ts)),entry_ts=str(stamp(ee)),reference_price=pp,p_down=ff.down,p_flat=ff.flat,p_up=ff.up,mu_bps=ff.mu,target=tt,paper_eligible=bool(valid and book.price is not None and event_idx==len(events)-1),observed_ns=now,signal_age_seconds=(now-ff.ts)/NS,entry_wait_seconds=(int(ee)-int(ff.ts))/NS,entry_to_check_seconds=(now-int(ee))/NS,execution_status=status if event_idx==len(events)-1 else "SUPERSEDED",paper_max_age_seconds=self.paper_max_age,strict_fresh=paper_fresh_bounded(now,int(ff.ts),price_ns,float(m["max_entry_wait_seconds"]),uncertainty),price_age_seconds=None if price_ns is None else (now-price_ns)/NS,would_change_position=wanted_change if event_idx==len(events)-1 else None,paper_price=book.price,paper_position_lots=book.lots,paper_equity=book.equity()))
                if cutoff and book.lots:
                    price_ns=tape.last_exchange_ns if self.source=='alor' else int(tape.last[0]) if tape.last is not None else None
                    cutoff_ns=pd.Timestamp(dt.replace(hour=23,minute=0,second=0,microsecond=0)).value
                    if book.price is not None and (self.source!='alor' or tape.healthy()) and cutoff_price_valid(self.now_ns(),price_ns,cutoff_ns,getattr(self.clock,'uncertainty_ns',0)):
                        book.fill(0,book.price,dt,'23:00_fresh_observed_trade_PROXY')
                    else:status='CUTOFF_UNRESOLVED'

                self.flush_fills(book)
                f=self.last_forecast; lag=(self.now_ns()-int(raw.t.iloc[-1]))/NS if len(raw) else self.view.get('lag')
                if tape.last is not None:lag=(self.now_ns()-(tape.last_exchange_ns if self.source=='alor' else tape.last[0]))/NS
                counts=dict(recovery_epochs=recovery_epochs,reference_segment_valid=recovery_epochs==0,position_unresolved=bool(cutoff and book.lots),reference_fills=getattr(strategy.reference,'fills',0),reference_episodes=getattr(strategy.reference,'episodes',0),events_count=events_count,superseded_count=superseded_count,stale_action_count=stale_action_count,no_change_count=no_change_count,live_decisions=max(0,strategy.decisions-warm_decisions),paper_max_age=self.paper_max_age,retry_count=self.view.get('retry_count',0))
                if self.source=='alor':counts.update(tape.telemetry(),batch_compute_ms=batch_compute_ms,entry_wait_seconds=entry_wait,entry_to_check_seconds=entry_to_check)
                if self.source!='alor' or len(raw) or cutoff or time.monotonic()-last_idle_publish>=1.:
                    self.journal(dict(kind='poll',day=today,**counts,observed_ns=self.now_ns(),lag_seconds=lag,signal_age_seconds=signal_age,raw_count=strategy.count,decisions=strategy.decisions,position_lots=book.lots,price=book.price,equity=book.equity(),status=('CUTOFF_UNRESOLVED' if book.lots else 'CUTOFF') if cutoff else 'PAUSED' if self.paused else status,**session_stats(book,baseline,fill_start,fee_start)))
                    last_idle_publish=time.monotonic()
                self.publish(**session_stats(book,baseline,fill_start,fee_start),**counts,session_day=today,execution_status=('CUTOFF_UNRESOLVED' if book.lots else 'CUTOFF') if cutoff else 'PAUSED' if self.paused else status,signal_age=signal_age,stale_count=stale_count,eligible_count=eligible_count,state='CUTOFF' if cutoff else 'READY_PAPER' if warmed else 'WARMING',price=book.price,equity=book.equity(),lots=book.lots,shares=book.lots*lot,entry=book.entry,fees=book.fees,target=strategy.reference.intended if strategy.reference else 0.,reference_equity=strategy.reference.equity if strategy.reference else self.capital,decisions=strategy.decisions,raw_count=strategy.count,forecast=None if f is None else dict(ts=str(stamp(f.ts)),down=f.down,flat=f.flat,up=f.up,mu=f.mu),chart=list(self.chart),fills=book.fills[-200:].copy(),fill_count=len(book.fills),lag=lag,updated=dt.isoformat(),error=None)
                self.stop_event.wait(max(.01 if self.source=='alor' else .05,self.poll-(time.monotonic()-start)))
            self.journal(dict(kind='session_stop',day=prev_day,position_lots=book.lots,position_unresolved=bool(book.lots),**session_stats(book,baseline,fill_start,fee_start)))
            self.publish(state='STOPPED',position_unresolved=bool(book.lots))
        except Exception as exc:
            print(f"[Mark6 {self.ticker}] HALTED: {type(exc).__name__}",file=sys.stderr,flush=True)
            traceback.print_tb(exc.__traceback__)
            message=f'{type(exc).__name__}: {exc}'
            if self.source=='alor':
                from src.agents.executor.alor_tape import AlorIntegrityError
                from live.mark6_alor_probe import safe_error
                message=f'{type(exc).__name__}: {exc if isinstance(exc,AlorIntegrityError) else safe_error(exc)}'
            values=dict(state='STOPPED' if self.stop_event.is_set() else 'HALTED',execution_status='STOPPED' if self.stop_event.is_set() else 'HALTED',error=None if self.stop_event.is_set() else message)
            if self.source=='alor' and provider is not None:
                late=getattr(getattr(provider,'buffer',None),'late_trade',None)
                if late is not None:
                    try:self.journal(dict(kind='late_trade',**late))
                    except Exception:pass
                try:values.update(provider.telemetry())
                except Exception:pass
            if book is not None:
                values.update(position_unresolved=bool(book.lots),lots=book.lots,shares=book.lots*book.lot_size,price=book.price,entry=book.entry,equity=book.equity(),fills=book.fills[-200:].copy(),fill_count=len(book.fills))
                if 'baseline' in locals():values.update(session_stats(book,baseline,fill_start,fee_start))
            self.publish(**values)
            try:self.journal(dict(kind='halt',observed_ns=self.now_ns(),error=message,position_lots=values.get('lots',0),position_unresolved=bool(values.get('lots',0))))
            except Exception:pass  # retain original error if the disk itself failed

        finally:
            if provider is not None:provider.close()

class Mark6Engine:
    execution_mode='paper'
    def __init__(self,root,models,total,poll=2.,paper_max_age=5.,source="moex"):
        if source=='alor' and len(models)>10:raise ValueError('ALOR allows at most 10 WebSocket connections; select at most 10 tickers')
        self.root=Path(root);self._clock_lock=RLock();self._shared_clock=None;self._clock_error=None
        budgets=allocate(total,list(models)); self.workers={t:Worker(root,t,p,budgets[t],poll,paper_max_age,source=source,clock_provider=self._paper_clock if source=='alor' else None) for t,p in models.items()}; self.running=False; self.automated_trading=True
    def _paper_clock(self):
        """One calibration per new engine; no simultaneous NTP bursts per ticker."""
        from src.agents.executor.alor_tape import PaperClock,AlorIntegrityError
        with self._clock_lock:
            if self._clock_error is not None:raise AlorIntegrityError(self._clock_error)
            if self._shared_clock is None:
                try:self._shared_clock=PaperClock(self.root)
                except AlorIntegrityError as exc:
                    self._clock_error=str(exc);raise
            return self._shared_clock
    def start(self):
        if self.running:return
        if any(w.thread is not None for w in self.workers.values()):raise RuntimeError('Create a new engine after stop')
        self.running=True
        for w in self.workers.values():w.start()
    def stop(self):
        self.running=False
        for w in self.workers.values():w.stop()
        # No join while rendering UI. A stopping worker cannot open another position.
    def set_paused(self,ticker,paused):self.workers[ticker].pause(paused)
    def set_automated_trading(self,enabled):
        self.automated_trading=bool(enabled)
        for w in self.workers.values():w.pause(not enabled)
    def snapshot(self):
        states={t:w.snapshot() for t,w in self.workers.items()}
        return {'running':self.running,'execution_mode':'paper','automated_trading':self.automated_trading,'tickers':states,'last_update':datetime.now(MSK),'poll_count':0,'errors':[f'{t}: {v["error"]}' for t,v in states.items() if v.get('error')],'meta':{}}
    def alive(self):return any(w.thread and w.thread.is_alive() for w in self.workers.values())

def install_and_start(engine):
    """Use the same process-wide controller as AFML; avoid double starts."""
    from live import trading_controller as c
    with c._LOCK:
        previous=c.get_engine()
        if previous is not None:
            if previous.snapshot().get('running') or (hasattr(previous,'alive') and previous.alive()):raise RuntimeError('Another terminal engine is still running')
            thread=getattr(previous,'thread',None)
            if thread is not None and thread.is_alive():raise RuntimeError('Previous worker is still stopping')
        c.install_engine(engine);c.start_engine()

if __name__=='__main__':
    import argparse
    from src.agents.executor.bundle import discover
    p=argparse.ArgumentParser(description='Mark 6 paper worker (no BCS orders)');p.add_argument('--tickers',nargs='+',required=True);p.add_argument('--capital',type=float,required=True);p.add_argument('--root',default='.');p.add_argument('--source',choices=['alor','moex'],default='alor');p.add_argument('--paper-max-age',type=float,choices=PAPER_AGE_LIMITS,default=5.,help='PAPER only: strict 5s or experimental delayed 30s');args=p.parse_args()
    root=Path(args.root);models=discover(root/'models/mark_6');engine=Mark6Engine(root,{t:models[t] for t in args.tickers},args.capital,paper_max_age=args.paper_max_age,source=args.source);install_and_start(engine)
    try:
        while engine.alive():
            print({t:{k:v.get(k) for k in ('state','data_source','wire_age_ms','clock_source','clock_offset_ms','clock_uncertainty_ms','alor_warm_rows','price','equity','lots','target','lag','reference_fills','session_fills','stale_count','stale_action_count','retry_count','error')} for t,v in engine.snapshot()['tickers'].items()},flush=True);time.sleep(5)
    except KeyboardInterrupt:pass
    finally:engine.stop()
