"""Independent multi-ticker paper worker. No broker POST from this module.
UI reads small immutable snapshots; provider/model calls are worker-only.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import deque
from pathlib import Path
from threading import Thread, Event, RLock
import time, json, uuid
import traceback
import sys
import pandas as pd
from src.agents.executor.bundle import Bundle
from src.agents.executor.market_data import Tape, warm_history, lot_size
from src.agents.executor.strategy import Strategy
from src.agents.executor.sizing import allocate, PaperPosition
from src.agents.executor.features import NS
from live.mark6_history import History, session_stats

MSK=ZoneInfo('Europe/Moscow')

def now_ns():return time.time_ns()

def stamp(ns):return pd.Timestamp(ns,unit='ns',tz='UTC').tz_convert('Europe/Moscow')

class Worker:
    def __init__(self,root,ticker,path,capital,poll=2.):
        self.root=Path(root); self.ticker=ticker; self.path=path; self.capital=capital; self.poll=poll
        self.stop_event=Event(); self.lock=RLock(); self.paused=False; self.cutover=now_ns(); self.thread=None
        self.view={'ticker':ticker,'capital':capital,'equity':capital,'state':'WARMING','lots':0,'price':None,'target':0.,'error':None,'chart':[],'fills':[]}
        self.chart=deque(maxlen=1500); self.last_forecast=None; self.session_id=uuid.uuid4().hex; self.logpath=self.root/'data/live_state/mark6'/self.session_id/f'{ticker}.jsonl'; self.logpath.parent.mkdir(parents=True,exist_ok=True)
        self.journaled=0; self.history=History(self.logpath); self.publish(logpath=str(self.logpath),session_id=self.session_id,execution_status="WARMING",signal_age=None,stale_count=0,eligible_count=0)
    def start(self):
        self.thread=Thread(target=self.run,name=f'mark6-{self.ticker}',daemon=True); self.thread.start()
    def stop(self):self.stop_event.set()
    def pause(self,paused):
        with self.lock:self.paused=paused; self.cutover=now_ns()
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
    def run(self):
        provider=None; book=None
        try:
            from src.data.providers.algopack_provider import AlgoPackProvider
            provider=AlgoPackProvider(mock=False,verify_ssl=True); b=Bundle(self.path); m=b.meta
            lot=lot_size(self.ticker); book=PaperPosition(self.capital,lot,m['research_roundtrip_bps']/20000.)
            today=datetime.now(MSK).date().isoformat(); hist,dates=warm_history(self.root,self.ticker,today)
            strategy=Strategy(b,hist,self.capital); tape=Tape(provider,self.ticker)
            self.journal(dict(kind="session_start",ticker=self.ticker,day=today,capital=self.capital,lot_size=lot,model=m,history_dates=dates,history_refs=[json.loads(h.to_json(orient="split",double_precision=15)) for h in hist]))
            raw=tape.read(today); self.history.tape(raw,now_ns(),armed=False,cutover_ns=0); strategy.push(raw,False); self.chart_update(raw)
            if len(raw):book.price=float(raw.price.iloc[-1])
            with self.lock:self.cutover=now_ns()
            self.publish(state='READY_PAPER',lot_size=lot,run_id=m['run_id'],window=b.w,horizon=b.h,policy=m['policy'],history_dates=dates)
            prev_day=today; baseline=book.equity(); fill_start=0; fee_start=0.; stale_count=0; eligible_count=0; status="WAITING_NEW_SIGNAL"; signal_age=None
            while not self.stop_event.is_set():
                start=time.monotonic(); dt=datetime.now(MSK); today=dt.date().isoformat(); cutoff=dt.hour>=23
                if today!=prev_day:
                    if book.lots and book.price is not None:book.fill(0,book.price,dt,'day_rollover_proxy')
                    # No decisions from today's startup/backfill.
                    self.flush_fills(book)
                    self.journal(dict(kind="day_end",day=prev_day,**session_stats(book,baseline,fill_start,fee_start)))
                    baseline=book.equity(); fill_start=len(book.fills); fee_start=book.fees; stale_count=0; eligible_count=0; status="WAITING_NEW_SIGNAL"; signal_age=None; self.last_forecast=None
                    self.journal(dict(kind="day_start",day=today,baseline=baseline))
                    raw=tape.read(today); self.history.tape(raw,now_ns(),armed=False,cutover_ns=0); strategy.push(raw,False); self.chart.clear(); self.chart_update(raw); prev_day=today
                    book.price=float(raw.price.iloc[-1]) if len(raw) else None
                    with self.lock:self.cutover=now_ns()
                else:
                    raw=tape.read(today); received_ns=now_ns(); self.chart_update(raw)
                    with self.lock:armed=not self.paused and not cutoff; boundary=self.cutover
                    events=strategy.push(raw,armed,boundary)
                    if len(raw):book.price=float(raw.price.iloc[-1])
                    if events:
                        f,entry_t,p,target=events[-1]; self.last_forecast=f
                        # Reference follows historical next trade. Paper uses latest observed trade,
                        # never replays multiple past orders. Even this is only an execution proxy.
                        now=now_ns(); signal_age=(now-f.ts)/NS; fresh=0<=now-f.ts<=m['max_entry_wait_seconds']*NS
                        with self.lock:
                            valid=fresh and not self.paused and not self.stop_event.is_set() and self.cutover==boundary and datetime.now(MSK).hour<23
                            before=len(book.fills)
                            if valid and book.price is not None:book.apply(target,book.price,stamp(now))
                            if not fresh: status="STALE_SIGNAL"; stale_count+=1
                            elif not valid: status="NOT_ARMED"
                            elif book.price is None: status="NO_PRICE"
                            else:
                                eligible_count+=1
                                status="FILLED" if len(book.fills)>before else ("INSUFFICIENT_CAPITAL" if not book.lots and abs(target)>1e-12 else "NO_POSITION_CHANGE")
                        self.flush_fills(book,signal_ts_ns=int(f.ts),signal_age_seconds=signal_age,model_target=float(target))
                        for event_idx,(ff,ee,pp,tt) in enumerate(events):
                            self.journal(dict(kind='decision',ts=str(stamp(ff.ts)),entry_ts=str(stamp(ee)),reference_price=pp,p_down=ff.down,p_flat=ff.flat,p_up=ff.up,mu_bps=ff.mu,target=tt,paper_eligible=bool(valid and book.price is not None and event_idx==len(events)-1),observed_ns=now,signal_age_seconds=(now-ff.ts)/NS,execution_status=status if event_idx==len(events)-1 else "SUPERSEDED",paper_price=book.price,paper_position_lots=book.lots,paper_equity=book.equity()))
                    self.history.tape(raw,received_ns,armed=armed,cutover_ns=boundary)
                if cutoff and book.lots and book.price is not None:book.fill(0,book.price,dt,'23:00_last_price_proxy')
                self.flush_fills(book)
                f=self.last_forecast; lag=(now_ns()-int(raw.t.iloc[-1]))/NS if len(raw) else self.view.get('lag')
                if tape.last is not None:lag=(now_ns()-tape.last[0])/NS
                self.journal(dict(kind='poll',day=today,observed_ns=now_ns(),lag_seconds=lag,signal_age_seconds=signal_age,raw_count=strategy.count,decisions=strategy.decisions,position_lots=book.lots,price=book.price,equity=book.equity(),status='CUTOFF' if cutoff else 'PAUSED' if self.paused else status,**session_stats(book,baseline,fill_start,fee_start)))
                self.publish(**session_stats(book,baseline,fill_start,fee_start),session_day=today,execution_status='CUTOFF' if cutoff else 'PAUSED' if self.paused else status,signal_age=signal_age,stale_count=stale_count,eligible_count=eligible_count,state='CUTOFF' if cutoff else 'READY_PAPER',price=book.price,equity=book.equity(),lots=book.lots,shares=book.lots*lot,entry=book.entry,fees=book.fees,target=strategy.reference.intended if strategy.reference else 0.,reference_equity=strategy.reference.equity if strategy.reference else self.capital,decisions=strategy.decisions,raw_count=strategy.count,forecast=None if f is None else dict(ts=str(stamp(f.ts)),down=f.down,flat=f.flat,up=f.up,mu=f.mu),chart=list(self.chart),fills=book.fills[-200:].copy(),fill_count=len(book.fills),lag=lag,updated=dt.isoformat(),error=None)
                self.stop_event.wait(max(.05,self.poll-(time.monotonic()-start)))
            self.journal(dict(kind='session_stop',day=prev_day,position_lots=book.lots,**session_stats(book,baseline,fill_start,fee_start)))
            self.publish(state='STOPPED')
        except Exception as exc:
            print(f"[Mark6 {self.ticker}] HALTED: {type(exc).__name__}",file=sys.stderr,flush=True)
            traceback.print_tb(exc.__traceback__)
            self.publish(state='HALTED',error=f'{type(exc).__name__}: {exc}')
        finally:
            if provider is not None:provider.close()

class Mark6Engine:
    execution_mode='paper'
    def __init__(self,root,models,total,poll=2.):
        budgets=allocate(total,list(models)); self.workers={t:Worker(root,t,p,budgets[t],poll) for t,p in models.items()}; self.running=False; self.automated_trading=True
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
    p=argparse.ArgumentParser(description='Mark 6 paper worker (no BCS orders)');p.add_argument('--tickers',nargs='+',required=True);p.add_argument('--capital',type=float,required=True);p.add_argument('--root',default='.');args=p.parse_args()
    root=Path(args.root);models=discover(root/'models/mark_6');engine=Mark6Engine(root,{t:models[t] for t in args.tickers},args.capital);install_and_start(engine)
    try:
        while engine.alive():
            print({t:{k:v.get(k) for k in ('state','price','equity','lots','target','lag','error')} for t,v in engine.snapshot()['tickers'].items()},flush=True);time.sleep(5)
    except KeyboardInterrupt:pass
    finally:engine.stop()
