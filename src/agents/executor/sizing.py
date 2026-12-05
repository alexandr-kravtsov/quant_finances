"""Whole-lot execution; full capital per nonzero side, independent of research fractional target."""
from decimal import Decimal, ROUND_FLOOR
import math

def allocate(total,tickers):
    if not tickers or len(set(tickers))!=len(tickers) or not math.isfinite(total) or total<=0: raise ValueError('Invalid allocation')
    return {t:total/len(tickers) for t in tickers}

def whole_lots(capital,price,lot_size,fee_rate=0.):
    if not all(math.isfinite(x) for x in (capital,price,fee_rate)) or price<=0 or int(lot_size)!=lot_size or lot_size<1 or fee_rate<0: raise ValueError('Invalid lot sizing')
    if capital<=0:return 0
    c,p,l,f=map(lambda x:Decimal(str(x)),(capital,price,lot_size,fee_rate))
    return int((c/(p*l*(1+f))).to_integral_value(rounding=ROUND_FLOOR))

class PaperPosition:
    def __init__(self,capital,lot_size,fee_rate):
        self.initial=capital; self.cash=capital; self.lot_size=lot_size; self.rate=fee_rate; self.lots=0; self.entry=None; self.fees=0.; self.fills=[]; self.price=None
    def equity(self,price=None):
        p=self.price if price is None else price
        return self.cash+self.lots*self.lot_size*(p or 0.)
    def fill(self,target,price,ts,reason='paper_proxy'):
        self.price=price; delta=target-self.lots
        if not delta: return
        shares=delta*self.lot_size; fee=abs(shares*price)*self.rate
        self.cash-=shares*price+fee; self.fees+=fee; self.lots=target
        self.entry=price if target else None
        self.fills.append(dict(ts=str(ts),side='BUY' if delta>0 else 'SELL',lots=abs(delta),shares=abs(shares),price=price,fee=fee,position_lots=target,equity=self.equity(),reason=reason))
    def apply(self,target,price,ts):
        self.price=price; side=int((target>1e-12)-(target< -1e-12)); old=int((self.lots>0)-(self.lots<0))
        if old==side: return
        if self.lots: self.fill(0,price,ts,'close_or_reverse_proxy')
        if side:
            n=whole_lots(min(self.initial,self.equity()),price,self.lot_size,self.rate)
            self.fill(side*n,price,ts,'full_capital_proxy')
