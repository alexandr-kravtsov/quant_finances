"""Offline causal cross-market execution. No broker or network calls.
All times are UTC integer nanoseconds; quotes are observable at available_ns.
"""
from dataclasses import dataclass,asdict
import math,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
NS=10**9

@dataclass(frozen=True)
class InstrumentSpec:
    ticker:str; multiplier:int; tick:float; tick_value:float; kind:str
    short_allowed:bool=False; margin_per_contract:float|None=None
    def __post_init__(self):
        if self.multiplier<=0 or self.tick<=0 or not math.isclose(self.tick*self.multiplier,self.tick_value,rel_tol=1e-8):raise ValueError('Inconsistent multiplier/tick value')
        if self.kind not in ('stock','perpetual'):raise ValueError('Unknown instrument type')

@dataclass(frozen=True)
class CostModel:
    broker_bps:float=0.; exchange_bps:float=0.; broker_tiers:tuple=(); slippage_ticks:int=0
    monthly_fixed_rub:float=0.; exchange_basis:str='fill_price'; source:str='UNVERIFIED_SCENARIO'
    def __post_init__(self):
        if min(self.broker_bps,self.exchange_bps,self.slippage_ticks,self.monthly_fixed_rub)<0:raise ValueError('Negative cost')
        if self.exchange_basis not in ('fill_price','settlement'):raise ValueError('Invalid fee basis')
        last=0
        for upper,fee in self.broker_tiers:
            if upper<=last or fee<0:raise ValueError('Invalid contract tiers')
            last=upper
    def contract_fee(self,volume):
        if not self.broker_tiers:return 0.
        for upper,fee in self.broker_tiers:
            if volume<=upper:return fee
        raise ValueError('Tariff tier missing for daily volume')

@dataclass(frozen=True)
class Config:
    signal_ticker:str; execution_ticker:str; data_provider:str; execution_broker:str; model_bundle:str
    execution_mode:str; instrument_spec:InstrumentSpec; cost_model:CostModel
    nominal_budget:float=100000.; cash_collateral:float|None=None; latency_ms:float=50.; max_age_s:float=5.; quote_age_s:float=5.
    size_units_verified:bool=False; funding_verified:bool=False
    def __post_init__(self):
        if self.execution_mode not in ('BBO','TRADE_PROXY'):raise ValueError('Research only; no broker execution')
        if self.signal_ticker not in ('GAZP','SBER') or self.execution_ticker not in (self.signal_ticker,self.signal_ticker+'F'):raise ValueError('Out of scope')
        if self.instrument_spec.ticker!=self.execution_ticker or self.nominal_budget<=0 or not 0<self.max_age_s<=5 or self.latency_ms<0 or self.quote_age_s<=0:raise ValueError('Invalid configuration')
        if self.execution_mode=='BBO' and not self.size_units_verified:raise ValueError('Verify size units before BBO experiment')


def int_ns(s):
    if pd.api.types.is_float_dtype(s) or s.isna().any():raise ValueError('Timestamps must be exact integer ns, not floats')
    if not pd.api.types.is_integer_dtype(s):
        if not s.astype(str).str.fullmatch(r'[0-9]+').all():raise ValueError('Invalid integer ns')
    return s.astype('int64')

def prepare_quotes(q,mode):
    q=q.copy(); required={'event_ns','available_ns','session'}|({'bid','ask','bid_size','ask_size'} if mode=='BBO' else {'price'})
    if not required<=set(q):raise ValueError(f'Missing quotes {required-set(q)}')
    for c in ('event_ns','available_ns'):q[c]=int_ns(q[c])
    if (q.available_ns<q.event_ns).any():raise ValueError('Availability before event')
    if mode=='TRADE_PROXY':q['bid']=q['ask']=q.price;q['bid_size']=q['ask_size']=np.inf
    if 'valid' not in q:q['valid']=True
    elif not pd.api.types.is_bool_dtype(q.valid) or q.valid.isna().any():raise ValueError('valid must be boolean')
    # Empty/crossed book notifications invalidate the previous snapshot, not disappear.
    q.loc[~q.valid,['bid','ask','bid_size','ask_size']]=[1.,1.,0.,0.]
    cols=['bid','ask','bid_size','ask_size'];q[cols]=q[cols].apply(pd.to_numeric,errors='raise')
    if q[cols].isna().any().any() or not np.isfinite(q[['bid','ask']]).all().all() or (q.bid<=0).any() or (q.ask<q.bid).any() or (q[['bid_size','ask_size']]<0).any().any():raise ValueError('Invalid quote')
    if mode=='BBO' and not np.isfinite(q[['bid_size','ask_size']]).all().all():raise ValueError('Missing BBO size')
    if q.session.isna().any():raise ValueError('Missing session')
    q=q.sort_values(['available_ns','event_ns'],kind='stable').reset_index(drop=True)
    # Ignore older exchange snapshots delivered after newer ones; never use future availability.
    keep=[]; latest={}
    for r in q.itertuples():
        k=r.session; ok=r.event_ns>=latest.get(k,-1);keep.append(ok)
        if ok:latest[k]=r.event_ns
    return q.loc[keep].reset_index(drop=True)

class Quotes:
    def __init__(self,q,mode):
        self.parts={str(k):g.reset_index(drop=True) for k,g in prepare_quotes(q,mode).groupby('session',sort=False)}
    def at(self,session,t,max_age=None):
        g=self.parts.get(str(session))
        if g is None:return None
        i=int(np.searchsorted(g.available_ns.to_numpy(),t,side='right'))-1
        if i<0:return None
        r=g.iloc[i]
        if not bool(r.valid):return None
        if max_age is not None and t-int(r.event_ns)>max_age*NS:return None
        return r

def targets_frame(s):
    s=s.copy(); required={'signal_ns','available_ns','session','target','close_ns'}
    if not required<=set(s):raise ValueError(f'Missing signals {required-set(s)}')
    for c in ('signal_ns','available_ns','close_ns'):s[c]=int_ns(s[c])
    if (s.available_ns<s.signal_ns).any() or (s.close_ns<=s.signal_ns).any() or not np.isfinite(s.target).all() or (s.target.abs()>1+1e-12).any():raise ValueError('Invalid targets')
    if s.duplicated(['session','signal_ns']).any() or (s.groupby('session').close_ns.nunique()!=1).any():raise ValueError('Ambiguous signals/session')
    return s.sort_values(['available_ns','signal_ns'],kind='stable')

def day_of(t):return str(pd.Timestamp(t,unit='ns',tz='UTC').tz_convert('Europe/Moscow').date())

def simulate(signals,quotes,cfg,funding=None):
    """Fixed nominal budget, fixed stock target stream; no use of future quotes.
    Snapshot BBO all-or-none with displayed size, not guaranteed fills. Funding is
    an explicit signed cash flow per long contract at an effective time.
    """
    s=targets_frame(signals);q=Quotes(quotes,cfg.execution_mode);spec=cfg.instrument_spec;c=cfg.cost_model
    pos=0;entry=None;cash=cfg.nominal_budget;mark=None;fills=[];attempts=[];equity=[];episodes=[];fund_rows=[];active=None;session=None;applied_target=0.
    events=[]
    for r in s.itertuples():events.append((int(r.available_ns)+round(cfg.latency_ms*1e6),1,'target',r))
    for sess,g in s.groupby('session'):events.append((int(g.close_ns.iloc[0]),2,'close',str(sess)))
    if funding is not None:
        f=funding.copy();f['event_ns']=int_ns(f.event_ns)
        if not {'session','cash_per_long_contract'}<=set(f) or not np.isfinite(f.cash_per_long_contract).all():raise ValueError('Invalid funding')
        if f.duplicated(['event_ns','session']).any():raise ValueError('Duplicate funding')
        for r in f.itertuples():events.append((int(r.event_ns),0,'funding',r))
    last_signal={};last_liq={};unresolved=False;halt_reason=None
    def trade(t,sess,target,signal,close=False):
        nonlocal pos,entry,cash,mark,active,applied_target
        row=q.at(sess,t,cfg.quote_age_s)
        reason=None;age=None if row is None else (t-int(row.event_ns))/NS;new=pos;delta=0
        if signal is not None and (t-int(signal)>cfg.max_age_s*NS):reason='STALE_SIGNAL'
        elif not close and abs(target-applied_target)<=1e-12:reason='NO_CHANGE'
        elif row is None:reason='NO_FRESH_QUOTE'
        else:
            mid=(float(row.ask)+float(row.bid))/2;mark=mid
            if target<0 and not spec.short_allowed:reason='SHORT_NOT_ALLOWED'
            else:
                # Conservative whole units using executable side price; same target budget for A/B.
                sizing_price=(float(row.ask)+c.slippage_ticks*spec.tick) if target>=0 else (float(row.bid)-c.slippage_ticks*spec.tick)
                new=0 if close else int(math.copysign(math.floor(abs(target)*cfg.nominal_budget/(sizing_price*spec.multiplier)),target))
                delta=new-pos
                if spec.kind=='perpetual' and new and (spec.margin_per_contract is None or cfg.cash_collateral is None):reason='MARGIN_UNVERIFIED'
                elif spec.kind=='perpetual' and new and abs(new)*spec.margin_per_contract>cfg.cash_collateral:reason='MARGIN_LIMIT'
                elif not delta:reason='NO_CHANGE';applied_target=target
                else:
                    side='ask' if delta>0 else 'bid';px=float(row[side]);size=float(row[side+'_size']);key=(sess,int(row.event_ns),side)
                    available=size-last_liq.get(key,0)
                    if abs(delta)>available:reason='INSUFFICIENT_DISPLAYED_SIZE'
                    else:
                        if cfg.execution_mode=='BBO' and not math.isclose(px/spec.tick,round(px/spec.tick),abs_tol=1e-6):raise ValueError('BBO not on price grid')
                        price=px+np.sign(delta)*c.slippage_ticks*spec.tick
                        if price<=0:raise ValueError('Nonpositive fill')
                        notional=abs(delta)*price*spec.multiplier
                        basis=float(row.get('settlement_basis_price',np.nan)) if c.exchange_basis=='settlement' else price
                        if not np.isfinite(basis) or basis<=0:raise ValueError('Missing verified fee settlement basis')
                        exch=round(abs(delta)*basis*spec.multiplier*c.exchange_bps/10000,2);broker=round(notional*c.broker_bps/10000,2)
                        realized=0.;old=pos
                        if old and np.sign(delta)!=np.sign(old):
                            closed=min(abs(old),abs(delta));realized=closed*np.sign(old)*(price-entry)*spec.multiplier;cash+=realized
                        cash-=exch+broker
                        if not old or old*new<0:entry=price if new else None
                        elif new==0:entry=None
                        elif abs(new)>abs(old):entry=(abs(old)*entry+abs(delta)*price)/abs(new)
                        if active is not None:
                            active['gross_pnl']+=realized;active['fill_indices'].append(len(fills))
                            if new==0 or old*new<0:
                                active['exit_ns']=t;episodes.append(active);active=None
                        if new and active is None:active=dict(session=sess,entry_ns=t,side=int(np.sign(new)),gross_pnl=0.,fill_indices=[len(fills)])
                        pos=new;applied_target=target;last_liq[key]=last_liq.get(key,0)+abs(delta)
                        fills.append(dict(session=sess,day=day_of(t),event_ns=int(row.event_ns),available_ns=int(row.available_ns),execution_ns=t,signal_ns=signal,quote_age_s=age,execution_latency_s=None if signal is None else (t-int(signal))/NS,qty=delta,position=pos,price=price,mid=mid,notional=notional,broker_fee=broker,exchange_fee=exch,spread_cost=abs(delta)*abs(px-mid)*spec.multiplier,slippage_cost=abs(delta)*abs(price-px)*spec.multiplier,gross_realized=realized,close=close))
                        reason='FILLED'
        attempts.append(dict(session=sess,execution_ns=t,signal_ns=signal,target=target,quote_age_s=age,execution_latency_s=None if signal is None else (t-int(signal))/NS,status=reason,requested_qty=delta,position=pos,close=close))
    for t,_,kind,r in sorted(events,key=lambda x:(x[0],x[1])):
        sess=str(r if kind=='close' else r.session)
        if session is not None and session!=sess and not pos:applied_target=0.;mark=None
        if session is not None and session!=sess and pos:
            unresolved=True;halt_reason='OPEN_POSITION_AT_SESSION_CHANGE';break
        if kind=='funding':
            amount=pos*float(r.cash_per_long_contract);cash+=amount;fund_rows.append(dict(session=sess,event_ns=t,amount=amount,position=pos));
            if active is not None:active['gross_pnl']+=amount
        elif kind=='close':
            if pos:trade(t,sess,0.,None,True)
            if pos:unresolved=True;halt_reason='UNRESOLVED_SESSION_CLOSE';
        else:
            if t>=int(r.close_ns):attempts.append(dict(session=sess,execution_ns=t,signal_ns=int(r.signal_ns),status='SESSION_CLOSED',target=r.target,close=False));continue
            if int(r.signal_ns)<=last_signal.get(sess,-1):attempts.append(dict(session=sess,execution_ns=t,signal_ns=int(r.signal_ns),status='SUPERSEDED',target=r.target,close=False));continue
            last_signal[sess]=int(r.signal_ns);trade(t,sess,float(r.target),int(r.signal_ns))
        session=sess;row=q.at(sess,t)
        if row is not None:mark=(float(row.ask)+float(row.bid))/2
        eq=cash+(pos*(mark-entry)*spec.multiplier if pos and mark is not None else 0.)
        equity.append(dict(event_ns=t,session=sess,equity_before_deferred_fees=eq,position=pos,mark=mark,mark_age_s=None if row is None else (t-int(row.event_ns))/NS))
        if unresolved:break
    F=pd.DataFrame(fills);A=pd.DataFrame(attempts)
    for frame,records in [(F,fills),(A,attempts)]:
        if len(frame):frame['signal_ns']=pd.array([r.get('signal_ns') for r in records],dtype='Int64')
    E=pd.DataFrame(equity);P=pd.DataFrame(episodes);U=pd.DataFrame(fund_rows)
    if len(F):
        F['daily_contract_volume']=F.groupby('day').qty.transform(lambda v:v.abs().sum());F['tier_fee']=F.apply(lambda r:abs(r.qty)*c.contract_fee(r.daily_contract_volume),axis=1) if c.broker_tiers else 0.
        F['broker_fee']+=F.tier_fee;F['total_fee']=F.broker_fee+F.exchange_fee
        months=F.day.str[:7];F['monthly_fixed_fee']=(~months.duplicated()).astype(float)*c.monthly_fixed_rub
        fee_events=F.groupby('execution_ns')[['tier_fee','monthly_fixed_fee']].sum().sum(axis=1).cumsum()
        E['equity']=E.equity_before_deferred_fees-np.array([fee_events.iloc[i] if i>=0 else 0. for i in np.searchsorted(fee_events.index.to_numpy(),E.event_ns.to_numpy(),side='right')-1])
        # Reversals share a fill: allocate fees proportional to closed/opened units instead of double counting.
        for i,p in P.iterrows():
            fees=0.
            for j in p.fill_indices:
                r=F.iloc[j];old=int(r.position-r.qty);new=int(r.position);weight=1.
                if old*new<0:weight=(abs(new) if j==p.fill_indices[0] else abs(old))/abs(r.qty)
                fees+=float(r.total_fee)*weight
            P.loc[i,'fees']=fees;P.loc[i,'net_pnl']=p.gross_pnl-fees
    elif len(E):E['equity']=E.equity_before_deferred_fees
    totals={k:float(F[k].sum()) if k in F else 0. for k in ['broker_fee','exchange_fee','spread_cost','slippage_cost','monthly_fixed_fee']}
    totals['funding']=float(U.amount.sum()) if len(U) else 0.
    manifest=dict(config=asdict(cfg),status='UNRESOLVED' if unresolved or pos else 'FINISHED',halt_reason=halt_reason,position=pos,fill_count=len(F),attempt_count=len(A),episode_count=len(P),fill_rate=float((A.status=='FILLED').sum()/max(1,A.status.isin(['FILLED','INSUFFICIENT_DISPLAYED_SIZE','NO_FRESH_QUOTE','STALE_SIGNAL']).sum())) if len(A) else None,costs=totals,final_marked_equity=float(E.equity.iloc[-1]) if len(E) else cfg.nominal_budget,limitations=['BBO snapshot execution model, not actual fills' if cfg.execution_mode=='BBO' else 'PROXY: last trade is not executable BBO','No queue position or depth beyond displayed top, no market impact model except explicit slippage','Daily fee tier applied to full realized daily contracts; verify broker-specific marginal/asset rules','Fixed budget; no compounding of target size; monthly fees not included in episode PnL','Historical account margin schedule and actual funding must be verified','Equity marked at last available midpoint, unresolved positions are not liquidated'])
    if spec.kind=='perpetual' and not cfg.funding_verified:manifest['limitations'].append('FUNDING UNVERIFIED: no economic conclusion')
    return dict(fills=F,attempts=A,episodes=P,equity=E,funding=U,manifest=manifest)

def save_result(result,out,inputs=()):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for k in ['fills','attempts','episodes','equity','funding']:result[k].to_csv(out/(k+'.csv'),index=False)
    m=dict(result['manifest']);m['inputs']=[dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in inputs]
    (out/'manifest.json').write_text(json.dumps(m,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    if len(result['equity']):
        import matplotlib.pyplot as plt
        e=result['equity'];fig,ax=plt.subplots();ax.plot(pd.to_datetime(e.event_ns,unit='ns',utc=True),e.equity);ax.set_title(m['config']['execution_ticker']+' | '+m['config']['execution_mode']);fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'equity.png');plt.close(fig)
    return m
