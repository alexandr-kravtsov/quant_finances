"""Regression: original MOEX columns + aliases emitted by AlgoPackProvider.
No network calls. Actual repository provider test runs when its source exists.
"""
from pathlib import Path
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from src.agents.executor import market_data as md
from src.agents.executor.features import normalize

DAY='2026-12-01'
ROOT=Path(__file__).resolve().parents[1]

def provider_frame(n=3, day=DAY):
    z=pd.DataFrame({'TRADENO':range(100,100+n),'PRICE':[100.25+i/100 for i in range(n)],
                    'QUANTITY':range(1,n+1),'BUYSELL':['B' if i%2 else 'S' for i in range(n)],
                    'ts':pd.date_range(day+' 10:00:00',periods=n,freq='s',tz='Europe/Moscow')})
    z['price']=z.PRICE;z['quantity']=z.QUANTITY;z['trade_id']=z.TRADENO
    z['side']=z.BUYSELL.map({'B':'buy','S':'sell'})
    return z


def expected(z):
    return normalize(z[['ts','TRADENO','PRICE','QUANTITY','BUYSELL']])


def test_original_exception_and_repaired_projection():
    z=provider_frame()
    with pytest.raises(TypeError,match='1-d array'):
        normalize(z)
    assert_frame_equal(normalize(md._trade_input(z)),expected(z))
    assert z.columns.tolist()==['TRADENO','PRICE','QUANTITY','BUYSELL','ts','price','quantity','trade_id','side']


@pytest.mark.parametrize('alias,value,key',[('price',999,'price'),('quantity',100,'quantity'),('trade_id',101,'tradeno'),('side','buy','buysell')])
def test_conflicting_alias_stops(alias,value,key):
    z=provider_frame();z.loc[0,alias]=value
    with pytest.raises(ValueError,match='Conflicting trade aliases for '+key):md._trade_input(z)


def test_historical_and_alias_only_formats():
    z=provider_frame();base=expected(z)
    assert_frame_equal(normalize(md._trade_input(z[['ts','TRADENO','PRICE','QUANTITY','BUYSELL']])),base)
    assert_frame_equal(normalize(md._trade_input(z[['ts','trade_id','price','quantity','side']])),base)
    assert_frame_equal(normalize(md._trade_input(z.rename(columns={'PRICE':'TRADEPRICE'}))),base)


def test_numeric_original_direction_not_overridden_by_derived_unknown():
    z=provider_frame();z['BUYSELL']=[-1,1,-1];z['side']='unknown'
    assert_frame_equal(normalize(md._trade_input(z)),expected(z))


def test_integer_trade_ids_not_rounded():
    z=provider_frame();z['TRADENO']=[2**53+1,2**53+2,2**53+3];z['trade_id']=z.TRADENO.astype(str)
    assert normalize(md._trade_input(z)).tradeno.tolist()==z.TRADENO.tolist()
    z['trade_id']=z.TRADENO.astype(float)
    with pytest.raises(ValueError,match='Unsafe float'):md._trade_input(z)


def test_warm_history_matches_canonical_source(monkeypatch,tmp_path):
    dates=pd.date_range('2026-11-25',periods=5).strftime('%Y-%m-%d').tolist()
    for day in dates:
        f=tmp_path/'data/realtime/GAZP'/day/'trades.parquet';f.parent.mkdir(parents=True);f.touch()
    monkeypatch.setattr(md.pd,'read_parquet',lambda path:provider_frame(45,path.parent.name))
    refs,used=md.warm_history(tmp_path,'GAZP',DAY)
    assert used==dates
    for day,ref in zip(dates,refs):assert_frame_equal(ref,md.reference(expected(provider_frame(45,day))))


def test_actual_provider_normalization_if_available():
    if not (ROOT/'src/data/providers/algopack_provider.py').is_file():
        pytest.skip('Actual repository AlgoPackProvider is not in this checkout')
    from src.data.providers.algopack_provider import AlgoPackProvider
    # No constructor, token, or HTTP call: only the real provider's pure parser.
    raw=pd.DataFrame({'TRADENO':[101,102],'TRADETIME':['10:00:00.123456789']*2,
                      'BOARDID':['TQBR']*2,'SECID':['GAZP']*2,'PRICE':[100.25,100.26],
                      'QUANTITY':[5,8],'VALUE':[501.25,802.08],'BUYSELL':['B','S'],
                      'SYSTIME':[DAY+' 10:00:01']*2})
    p=AlgoPackProvider.__new__(AlgoPackProvider)
    z=md._canonical_page(p,raw,'GAZP',DAY)
    assert z.tradeno.tolist()==[101,102] and z.quantity.tolist()==[5,8]
    assert z.price.tolist()==[100.25,100.26] and z.s.tolist()==[1,-1]
    assert z.t.tolist()==[pd.Timestamp(DAY+' 10:00:00.123456789',tz='Europe/Moscow').value]*2
