"""Reuse AlgoPackProvider transport and parsers, but enforce cursor continuity.
The old recent-tail endpoint is not a completeness guarantee (server page cap).
"""
from pathlib import Path
import pandas as pd
import requests
from .features import normalize, merge, reference

class Tape:
    def __init__(self,provider,ticker):
        self.provider=provider; self.ticker=ticker; self.day=None; self.offset=0; self.anchor=None; self.last=None
    def read(self,day):
        from src.data.providers.algopack_provider import ENDPOINTS, _parse_moex_block
        p=self.provider
        if p.mock: raise RuntimeError('Mock AlgoPack is not a real market tape')
        if day!=self.day: self.day=day; self.offset=0; self.anchor=None; self.last=None
        url=p.base_url+ENDPOINTS['trades'].format(ticker=self.ticker)
        def page(start):
            # Provider's legacy _request hardcodes verify=False. Reuse its session
            # (auth/retry/timeout), but require TLS for this adapter.
            r=p._session.get(url,params={'from':day,'till':day,'start':start,'limit':5000},timeout=p.timeout,verify=True); r.raise_for_status(); result=r.json()
            c=result.get('trades.cursor',{}).get('data',[])
            if not c or len(c[0])<3: raise RuntimeError('Missing AlgoPack trade cursor; cannot certify tape completeness')
            ix,total,psize=map(int,c[0][:3]); df=_parse_moex_block(result,'trades')
            if ix!=start or total<0 or (len(df)>0 and psize<=0): raise RuntimeError('Invalid cursor offset')
            return total,df
        start=max(0,self.offset-1); total,raw=page(start); goal=total
        if goal<self.offset: raise RuntimeError('Tape cursor moved backwards')
        frames=[]; pos=start
        while pos<goal:
            if raw.empty: raise RuntimeError('Unexpected empty trade page')
            n=min(len(raw),goal-pos); frames.append(raw.iloc[:n]); pos+=n
            if pos<goal:
                observed,raw=page(pos)
                if observed<goal: raise RuntimeError('Tape shrank during pagination')
        if not frames:return normalize(None)
        raw=pd.concat(frames,ignore_index=True)
        # Check anchor by original row position before provider sorts by time.
        raw_ids=raw.columns.to_series().astype(str).str.lower()
        names=raw_ids[raw_ids.isin(['tradeno','trade_id'])].index.tolist()
        if not names:raise RuntimeError('No trade ID in cursor page')
        ids=raw[names[0]]
        if self.anchor is not None and int(ids.iloc[0])!=self.anchor[1]:raise RuntimeError('Cursor anchor not at expected offset')
        last_id=int(ids.iloc[-1])
        z=normalize(p._normalize_trades(raw,self.ticker,day))
        if len(z)!=len(raw) or int(z.tradeno.iloc[-1])!=last_id or not z.day.eq(day).all(): raise RuntimeError('Invalid/duplicate/cross-day records in online cursor')
        if self.anchor is not None:
            same=z[z.tradeno.eq(self.anchor[1])]
            if len(same)!=1 or (int(same.t.iloc[0]),int(same.tradeno.iloc[0]),float(same.price.iloc[0]),float(same.quantity.iloc[0]),int(same.s.iloc[0]))!=self.anchor: raise RuntimeError('Cursor overlap mismatch')
            z=z[~z.tradeno.eq(self.anchor[1])].reset_index(drop=True)
        if len(z):
            if self.last is not None and (int(z.t.iloc[0]),int(z.tradeno.iloc[0]))<=self.last: raise RuntimeError('Late/out-of-order trade: restart required')
            self.anchor=(int(z.t.iloc[-1]),int(z.tradeno.iloc[-1]),float(z.price.iloc[-1]),float(z.quantity.iloc[-1]),int(z.s.iloc[-1])); self.last=self.anchor[:2]
        if len(z)!=goal-self.offset: raise RuntimeError('Cursor row count mismatch')
        self.offset=goal
        return z

def warm_history(root, ticker, today, provider=None):
    """Use newest available completed local sessions, grouped by actual MSK date."""
    base=Path(root)/'data/realtime'/ticker
    paths=sorted(base.glob('*/trades.parquet'),reverse=True)
    frames=[]
    # Include today's folder and neighbors because research canonicalizes actual dates.
    for path in paths[:20]:
        z=normalize(pd.read_parquet(path)); frames.append(z[z.day<today])
    if not frames: raise RuntimeError(f'{ticker}: no historical trades in {base}')
    z=merge(frames); history=[]; used=[]
    for day,g in z.groupby('day',sort=True):
        r=reference(g)
        if not r.empty: history.append(r); used.append(day)
    if len(history)<5: raise RuntimeError(f'{ticker}: need five completed usable sessions, found {len(history)}')
    return history[-5:],used[-5:]

def lot_size(ticker):
    """MOEX ISS security reference, TQBR; never assume one share per lot."""
    url=f'https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{ticker}.json'
    r=requests.get(url,params={'iss.only':'securities','securities.columns':'SECID,BOARDID,LOTSIZE'},timeout=10); r.raise_for_status(); b=r.json()['securities']; df=pd.DataFrame(b['data'],columns=b['columns'])
    row=df[df.SECID.eq(ticker)&df.BOARDID.eq('TQBR')]
    if len(row)!=1: raise RuntimeError(f'{ticker}: cannot verify lot size')
    value=float(row.LOTSIZE.iloc[0]); n=int(value)
    if n<=0 or n!=value: raise RuntimeError('Invalid MOEX lot size')
    return n
