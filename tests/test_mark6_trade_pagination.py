"""Wire-level mock of cursorless MOEX trades, including actual documented columns."""
import sys
import types
import pandas as pd
import pytest
from src.agents.executor import market_data as md

DAY='2026-12-01'
COLS=['TRADENO','TRADETIME','BOARDID','SECID','PRICE','QUANTITY','BUYSELL','SYSTIME']
ROWS=[[i,t,'TQBR','GAZP',100.0+j,1,'B' if j%2 else 'S',DAY+' 10:00:10'] for j,(i,t) in enumerate(zip([101,106,200,222,500,700,888],['10:00:00.123456789','10:00:00.123456789','10:00:01','10:00:02','10:00:03','10:00:04','10:00:05']))]

@pytest.fixture
def provider(monkeypatch):
    mod=types.ModuleType('src.data.providers.algopack_provider')
    mod.ENDPOINTS={'trades':'/trades/{ticker}'}
    mod._parse_moex_block=lambda res,name:pd.DataFrame(res[name]['data'],columns=res[name]['columns'])
    monkeypatch.setitem(sys.modules,mod.__name__,mod)
    monkeypatch.setattr(md,'moex_verify',lambda:True)
    class Response:
        def __init__(self,result):self.result=result
        def raise_for_status(self):pass
        def json(self):return self.result
    class Provider:
        mock=False;base_url='https://mock';timeout=1
        def __init__(self):
            self._session=self;self.rows=[r.copy() for r in ROWS];self.n=5;self.cap=2;self.calls=[];self.fault=None;self.grow=False
        def get(self,url,params,timeout,verify):
            assert verify is True
            self.calls.append(params.copy());data=self.rows[:self.n]
            if params.get('reversed')==1:
                rows=data[-1:] if data else []
                if self.grow:self.n=len(self.rows);self.grow=False
            else:
                anchor=params.get('tradeno',0)
                if self.fault=='ignore':anchor=0
                rows=[r for r in data if r[0]>=anchor]
                if self.fault=='skip_anchor' and anchor:rows=[r for r in rows if r[0]!=anchor]
                if self.fault=='skip_tip' and anchor:rows=[r for r in rows if r[0]!=self.rows[4][0]]
                if self.fault=='mutate' and anchor and rows:rows=[r.copy() for r in rows];rows[0][4]+=1
                if self.fault=='repeat' and anchor and rows:rows=rows[:1]
                rows=rows[:self.cap]
            return Response({'trades':{'columns':COLS,'data':rows}})
        def _normalize_trades(self,raw,*args):
            # Mirrors the existing provider's TRADETIME parser; actual time-only
            # values must have been expanded before it is called.
            assert raw.TRADETIME.str.startswith(DAY+' ').all() or self.fault=='wrong_day'
            raw=raw.copy();raw['ts']=pd.to_datetime(raw.TRADETIME,format='mixed').dt.tz_localize('Europe/Moscow')
            # Real AlgoPackProvider retains uppercase source and adds lowercase aliases.
            raw['trade_id']=raw.TRADENO;raw['price']=raw.PRICE;raw['quantity']=raw.QUANTITY
            raw['side']=raw.BUYSELL.map({'B':'buy','S':'sell'}).fillna('unknown')
            return raw
    return Provider()


def test_cursorless_short_pages_and_same_time(provider):
    tape=md.Tape(provider,'GAZP');z=tape.read(DAY)
    assert tape.mode=='tradeno' and tape.offset==5
    assert z.tradeno.tolist()==[101,106,200,222,500] and z.t.iloc[0]==z.t.iloc[1]
    assert z.t.iloc[0]==pd.Timestamp(DAY+' 10:00:00.123456789',tz='Europe/Moscow').value
    assert z.s.tolist()==[-1,1,-1,1,-1]
    provider.n=7;delta=tape.read(DAY)
    assert delta.tradeno.tolist()==[700,888] and tape.offset==7
    n=len(provider.calls);assert tape.read(DAY).empty and len(provider.calls)==n+1
    assert all(p.get('next_trade')==0 for p in provider.calls if 'tradeno' in p)


def test_fixed_watermark_excludes_new_arrivals(provider):
    provider.grow=True;provider.cap=4;tape=md.Tape(provider,'GAZP')
    assert tape.read(DAY).tradeno.tolist()==[101,106,200,222,500]
    assert tape.read(DAY).tradeno.tolist()==[700,888]


@pytest.mark.parametrize('fault,match',[('ignore','anchor missing'),('skip_anchor','anchor missing'),('mutate','overlap mismatch'),('repeat','no progress')])
def test_bad_continuation_does_not_commit(provider,fault,match):
    tape=md.Tape(provider,'GAZP');tape.read(DAY);prev=(tape.offset,tape.anchor,tape.last)
    provider.n=7;provider.fault=fault
    with pytest.raises(RuntimeError,match=match):tape.read(DAY)
    assert (tape.offset,tape.anchor,tape.last)==prev
    provider.fault=None;assert tape.read(DAY).tradeno.tolist()==[700,888]


def test_missing_watermark_not_silently_skipped(provider):
    provider.grow=True;provider.fault='skip_tip';tape=md.Tape(provider,'GAZP')
    with pytest.raises(RuntimeError,match='watermark missing'):tape.read(DAY)
    assert tape.offset==0 and tape.anchor is None


def test_empty_start_and_tape_disappears(provider):
    provider.n=0;tape=md.Tape(provider,'GAZP');assert tape.read(DAY).empty
    provider.n=3;assert len(tape.read(DAY))==3
    provider.n=0
    with pytest.raises(RuntimeError,match='disappeared'):tape.read(DAY)


def test_old_exchange_date_not_relabelled_today(provider):
    provider.fault='wrong_day';provider.rows[4][-1]='2026-11-30 10:00:10'
    with pytest.raises(RuntimeError,match='cross-day'):md.Tape(provider,'GAZP').read(DAY)


def test_wrong_ticker_and_bad_side(provider):
    provider.rows[4][3]='ROSN'
    with pytest.raises(RuntimeError,match='Unexpected secid'):md.Tape(provider,'GAZP').read(DAY)
    provider.rows[4][3]='GAZP';provider.rows[1][6]='?'
    with pytest.raises(RuntimeError,match='Invalid/duplicate'):md.Tape(provider,'GAZP').read(DAY)


def test_watermark_backward(provider):
    tape=md.Tape(provider,'GAZP');tape.read(DAY);provider.n=4
    with pytest.raises(RuntimeError,match='moved backwards'):tape.read(DAY)


def test_day_reset(provider):
    tape=md.Tape(provider,'GAZP');tape.read(DAY)
    provider.n=0;assert tape.read('2026-12-02').empty
    assert tape.offset==0 and tape.last is None
