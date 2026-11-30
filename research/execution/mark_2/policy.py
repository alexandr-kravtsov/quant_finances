"""Research-only single net position simulator; no production changes."""
import numpy as np
import pandas as pd

def simulate(bars, signals, *, mode='reverse', entry=.55, exit_conf=.60, fraction=1., commission=.0004, slippage=0., pt=2.4, sl=1.5, horizon=60, cutoff=23):
    assert 0 < fraction <= 3 and .5 <= entry <= 1 and .5 <= exit_conf <= 1
    b=bars.sort_index(); assert b.index.is_unique and b.index.tz is not None
    s=signals.reindex(b.index); cash=1e6; qty=0.; opened=0; stop=take=0.; pending=None; trades=[]; equity=[]; ep=fee0=0.; et=None
    def close(raw,t,reason):
        nonlocal cash,qty
        px=raw*(1-np.sign(qty)*slippage); fee=abs(qty*px)*commission; gross=qty*(px-ep); cash+=gross-fee
        trades.append(dict(entry_time=et,exit_time=t,reason=reason,gross=gross,fees=fee+fee0,net=gross-fee-fee0,notional=abs(qty*ep)))
        qty=0.
    for i,(t,r) in enumerate(b.iterrows()):
        o,h,l,c=map(float,[r.OPEN,r.HIGH,r.LOW,r.CLOSE]); local=t.tz_convert('Europe/Moscow'); last=i==len(b)-1
        # Conservative session proxy: no new orders on final bar before cutoff/day boundary.
        nxt=b.index[i+1].tz_convert('Europe/Moscow') if not last else local
        end=last or nxt.date()!=local.date() or (local.hour<cutoff<=nxt.hour) or local.hour>=cutoff
        if pending is not None:
            side,target=pending; pending=None
            if qty and side!=np.sign(qty): close(o,t,'signal_exit')
            if not qty and side and not end and cash>0 and np.isfinite(target) and target>0:
                ep=o*(1+side*slippage); qty=side*cash*fraction/ep; fee0=abs(qty*ep)*commission; cash-=fee0; et=t; opened=i; stop=ep*(1-side*sl*target); take=ep*(1+side*pt*target)
        if qty:
            long=qty>0; hit_sl=l<=stop if long else h>=stop; hit_tp=h>=take if long else l<=take
            if hit_sl: close(min(o,stop) if long else max(o,stop),t,'SL')
            elif hit_tp: close(take,t,'TP')
            elif i-opened+1>=horizon: close(c,t,'vertical')
            elif end: close(c,t,'session')
        equity.append(cash+qty*(c-ep))
        if end: continue
        p=s.iloc[i].get('p_up',np.nan); target=s.iloc[i].get('target',np.nan)
        if not np.isfinite(p): continue
        side=1 if p>=entry else -1 if p<=1-entry else 0
        if not qty and side: pending=(side,target)
        elif qty and mode!='barriers' and side==-np.sign(qty) and max(p,1-p)>=exit_conf:
            pending=(side if mode=='reverse' else 0,target)
    tr=pd.DataFrame(trades); eq=pd.Series(equity,index=b.index); net=tr.net if len(tr) else pd.Series(dtype=float)
    return dict(total_return=eq.iloc[-1]/1e6-1,trades=len(tr),gross=tr.gross.sum() if len(tr) else 0,fees=tr.fees.sum() if len(tr) else 0,expectancy=(net/tr.notional).mean() if len(tr) else np.nan,pf=net[net>0].sum()/max(1e-12,-net[net<0].sum()),drawdown=(eq/eq.cummax()-1).min()),tr,eq
