"""Group-complete timestamp feed. Features use all trades, decisions first timestamp per 5s bucket."""
from src.tradeflow import session_clock as clock
from collections import deque
import numpy as np
import pandas as pd
from .features import NS, Window, Regime, arrays, thresholds, reference, merge
from .policy import Forecast, Policy, Reference

class Strategy:
    def __init__(self,bundle,history,capital,capture=False,*,offline_plans=None):
        self.offline_plans=offline_plans
        if len(history)<5: raise ValueError('Need five usable completed sessions')
        self.bundle=bundle; self.history=deque(history[-5:],maxlen=5); self.capital=capital; self.day=None
        self.pending=None; self.bucket=None; self.forecast=None; self.last_price=None; self.last_t=None; self.count=0; self.decisions=0; self.ref_rows=[]; self.reference=None; self.trace=[]; self.capture=capture; self.predictions=[]
    def new_day(self,day):
        if self.day is not None:
            self._flush_pending()
            self._require_flat()
            if self.ref_rows: self.history.append(pd.DataFrame(self.ref_rows,columns=['tfi','activity','move'],dtype='float32'))
        m=self.bundle.meta; equity=self.reference.equity if self.reference else self.capital
        self.reference=Reference(Policy(m['policy'],m['signal_scale'],m['horizon_seconds'],m['policy_params'],m['research_roundtrip_bps']),equity)
        self.exit_plan=self.offline_plans[day] if self.offline_plans is not None else None
        self.cutoff=self.exit_plan.at if self.exit_plan else clock.cutoff_ns(day,"23:00")
        self.close_tick=None
        self.day=day; self.base=Window(25); self.dynamic=Window(self.bundle.w); self.regime=Regime(thresholds(self.history)); self.pending=None; self.bucket=None; self.forecast=None; self.ref_rows=[]
    def _consume(self,z,armed,cutover,allow_entry=True):
        # z has completed timestamp groups only; vectorized rolling over all rows.
        if z is None or z.empty: return []
        t,p,q,s=arrays(z); bf=self.base.push(t,p,q,s); wf=self.dynamic.push(t,p,q,s)
        ends=np.r_[np.flatnonzero(t[1:]!=t[:-1]),len(t)-1]; starts=np.r_[0,ends[:-1]+1]; out=[]
        for a,b in zip(starts,ends):
            tt=int(t[a]); price=float(p[a]); self.last_t=tt; self.last_price=float(p[b]); self.count+=b-a+1
            if tt>=self.cutoff and self.close_tick is None:
                if self.exit_plan:
                    if tt!=self.exit_plan.ts or not np.any(p[a:b+1]==self.exit_plan.price):
                        raise clock.MissingClose(f"{self.day} — лента не соответствует плану")
                    self.close_tick=tt
                    self.reference.close(self.exit_plan.price)
                elif tt-self.cutoff<=clock.WAIT:
                    self.close_tick=tt
                    self.reference.close(price)
            # Previous decision eligible at first strictly later timestamp, <= wait.
            if self.forecast is not None:
                f=self.forecast; self.forecast=None
                if allow_entry and tt<self.cutoff and 0<tt-f.ts<=self.bundle.meta['max_entry_wait_seconds']*NS and armed and f.ts>cutover:
                    target=self.reference.decision(f,tt,price); out.append((f,tt,price,target))
                    if self.capture:self.trace.append(dict(ts=f.ts,entry_ts=tt,entry_price=price,target=target,qty=self.reference.qty,equity=self.reference.equity,fees=self.reference.fees))
            bucket=tt//(5*NS)
            if bucket==self.bucket: continue
            self.bucket=bucket; base=bf.iloc[b]; regime=self.regime.update(tt,base)
            if regime is None: continue
            self.ref_rows.append([base.tfi,base.activity,base.move]); self.decisions+=1
            if not armed or tt<=cutover: continue
            pp,mu,mat,k,db=self.bundle.predict(wf.iloc[b],regime)
            self.forecast=Forecast(tt,float(p[b]),*map(float,pp),mu)
            if self.capture:self.predictions.append(dict(ts=tt,price=float(p[b]),p_down=float(pp[0]),p_flat=float(pp[1]),p_up=float(pp[2]),mu_bps=float(mu),matrix=mat.copy().ravel(),kmeans=k,dbscan=db,base=base.copy()))
        return out
    def push(self,z,armed=False,cutover=0):
        if z.empty: return []
        out=[]
        for day,g in z.groupby('day',sort=False):
            if self.day!=day: self.new_day(day)
            if self.pending is not None: g=merge([self.pending,g])
            last=g.t.iloc[-1]; complete=g[g.t<last]; self.pending=g[g.t==last].copy()
            self._last_armed,self._last_cutover=armed,cutover
            out.extend(self._consume(complete,armed,cutover))
        return out
    def push_complete(self,z,armed=False,cutover=0):
        """ALOR-only: transport sealed each timestamp group before delivery.
        Ordinary push/replay contract is unchanged. No double group buffering.
        """
        if z.empty:return []
        if self.pending is not None:raise RuntimeError('Cannot mix sealed and unsealed feeds')
        out=[]
        for day,g in z.groupby('day',sort=False):
            if self.day!=day:self.new_day(day)
            if self.last_t is not None and self.day==day and self.count and int(g.t.iloc[0])<=self.last_t:
                raise RuntimeError('Sealed group chronology violated')
            out.extend(self._consume(g,armed,cutover))
        return out

    def _require_flat(self):
        if self.reference and self.reference.qty:
            raise clock.MissingClose(f'{self.day} — позиция {self.reference.qty} осталась открытой, нет цены выхода')

    def _flush_pending(self):
        if self.pending is not None:
            self._consume(self.pending,self._last_armed,self._last_cutover)
            self.pending=None

    def finish_replay(self):
        self._flush_pending()
        self._require_flat()
