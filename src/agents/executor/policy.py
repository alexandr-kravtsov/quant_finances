"""Pure policy copied from execution_core_mark_6_4, with independent reference accounting."""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Forecast:
    ts: int
    price: float
    down: float
    flat: float
    up: float
    mu: float

class Policy:
    def __init__(self, mode, scale, h, params=None, cost=6.):
        if mode not in {'timed','reverse','close_only','latest','active','utility','flat','long_hold'}: raise ValueError(mode)
        self.mode=mode; self.scale=max(float(scale),1e-9); self.h=h; self.cost=cost
        self.params=dict(threshold=.1,step=.5,band=0.,edge=0.,risk=1.,decay=1.) | (params or {})
        self.expiry=-1.; self.history=deque(); self.num=self.den=0.; self.last=None
    def target(self, ts, et, p, forecast, qty, equity, intended):
        if not math.isfinite(equity) or equity<=0: raise ValueError('Invalid equity')
        m=self.mode; a=self.params; raw=forecast.up-forecast.down
        if m=='active':
            tau=max(1.,self.h*a['decay'])
            if self.last is not None:
                d=math.exp(-(ts-self.last)/tau); self.num*=d; self.den*=d
            while self.history and ts-self.history[0][0]>=self.h:
                t,v=self.history.popleft(); d=math.exp(-(ts-t)/tau); self.num-=d*v; self.den-=d
            self.history.append((ts,raw)); self.num+=raw; self.den+=1; self.last=ts
            raw=self.num/max(self.den,1e-12)
        s=raw/self.scale; side=float(np.sign(s)); threshold=a['threshold']; target=intended
        if m=='timed':
            if qty!=0 and et>=self.expiry: target=0.
            elif qty==0 and abs(s)>=threshold: target=side; self.expiry=et+self.h
        elif m=='reverse':
            if abs(s)>=threshold: target=side
        elif m=='close_only':
            if abs(s)>=threshold:
                if qty==0: target=side
                elif qty*side<0: target=0.
        elif m in ('latest','active'):
            desired=0. if abs(s)<threshold else min(1.,max(-1.,s))
            target=min(1.,max(-1.,np.round(desired/a['step'])*a['step']))
            if abs(target-intended)<a['band']: target=intended
        elif m=='utility':
            w=qty*p/equity; mu=forecast.mu; best=w*mu-a['risk']*w*w
            for j in range(int(round(2/a['step']))+1):
                cand=-1.+j*a['step']
                if abs(cand-w)<a['band']: continue
                value=cand*mu-(self.cost/2.+a['edge'])*abs(cand-w)-a['risk']*cand*cand
                if value>best+1e-12: best=value; target=cand
        elif m=='flat': target=0.
        elif m=='long_hold': target=1.
        return float(target)

class Reference:
    """Continuous quantity, research fill price and fees; NOT broker state."""
    def __init__(self,policy,capital=1e6):
        self.policy=policy; self.equity=capital; self.qty=0.; self.intended=0.; self.prev=None; self.fees=0.; self.gross=0.; self.fills=0; self.episodes=0; self.origin=None
    def mark(self,p):
        if self.prev is not None:
            pnl=self.qty*(p-self.prev); self.equity+=pnl; self.gross+=pnl
        self.prev=p
    def decision(self,f,entry_t,p):
        self.mark(p)
        if self.origin is None:self.origin=f.ts
        target=self.policy.target((f.ts-self.origin)/1e9,(entry_t-self.origin)/1e9,p,f,self.qty,self.equity,self.intended)
        if abs(target-self.intended)>1e-12:
            new=target*self.equity/p; notional=abs((new-self.qty)*p)
            if notional>1e-7:
                if self.qty and (new==0 or new*self.qty<0): self.episodes+=1
                fee=notional*self.policy.cost/20000.; self.fees+=fee; self.equity-=fee; self.fills+=1; self.qty=new; self.intended=target
        return self.intended
    def close(self,p):
        self.mark(p)
        if self.qty:
            fee=abs(self.qty*p)*self.policy.cost/20000.; self.fees+=fee; self.equity-=fee; self.fills+=1; self.episodes+=1
        self.qty=0.; self.intended=0.
