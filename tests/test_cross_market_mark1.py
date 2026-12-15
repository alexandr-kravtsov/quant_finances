import json
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from research.cross_market.mark_1.core import NS,Quotes,prepare_quotes,simulate,CostModel
from research.cross_market.mark_1.workflow import demo,run_execution,run_diagnostics
from research.cross_market.mark_1.diagnostics import aligned,transfer_diagnostics

def test_future_quote_not_used():
    s,a,b,f,c,*_=demo();r=s.iloc[0];t=int(r.available_ns);g=a[a.session==r.session];q=Quotes(g,'BBO');x=q.at(r.session,t);assert x.available_ns<=t and x.event_ns<=t
    g=g.iloc[:2].copy();g.loc[g.index[1],'available_ns']=int(g.event_ns.iloc[1])+10*NS
    q=Quotes(g,'BBO');assert q.at(r.session,int(g.event_ns.iloc[1])+NS).event_ns==g.event_ns.iloc[0]

def test_late_old_quote_not_overwrite():
    _,a,*_=demo();q=a.iloc[:3].copy();q.loc[q.index[0],'available_ns']=q.event_ns.iloc[2]+NS
    p=prepare_quotes(q,'BBO');assert len(p)==2 and p.event_ns.iloc[-1]==q.event_ns.iloc[2]

def test_timestamp_float_rejected():
    _,a,*_=demo();a['event_ns']=a.event_ns.astype(float)
    with pytest.raises(ValueError):prepare_quotes(a,'BBO')

def test_same_signal_side_and_causality():
    s,a,b,f,c,*_=demo();res=[simulate(s,a,c[0]),simulate(s,b,c[1],f)]
    for r,conf in zip(res,c):
        x=r['fills'];assert len(x)>0 and (x.available_ns<=x.execution_ns).all();assert (x.event_ns<=x.available_ns).all();assert (x.quote_age_s<=5).all();assert (x.execution_latency_s.dropna()<=5).all();assert (x.loc[x.qty>0,'price']>x.loc[x.qty>0,'mid']).all();assert (x.loc[x.qty<0,'price']<x.loc[x.qty<0,'mid']).all();assert r['manifest']['status']=='FINISHED';assert x.signal_ns.dtype=='Int64'
    assert np.array_equal(res[0]['fills'].signal_ns.fillna(-1),res[1]['fills'].signal_ns.fillna(-1))

def test_stale_signal_and_size_reject():
    s,a,b,f,c,*_=demo();conf=replace(c[0],latency_ms=6000);r=simulate(s,a,conf);assert r['fills'].empty and 'STALE_SIGNAL' in set(r['attempts'].status)
    a['ask_size']=a['bid_size']=0;r=simulate(s,a,c[0]);assert r['fills'].empty and 'INSUFFICIENT_DISPLAYED_SIZE' in set(r['attempts'].status)

def test_close_not_fabricated():
    s,a,_,_,c,*_=demo();r=s.iloc[[0]].copy();r['target']=1.;a=a[a.event_ns<=r.available_ns.iloc[0]];x=simulate(r,a,c[0]);assert x['manifest']['status']=='UNRESOLVED' and len(x['fills'])==1 and x['manifest']['position']!=0

def test_tiers_actual_contract_count_and_funding():
    s,a,b,f,c,*_=demo();conf=replace(c[1],cost_model=CostModel(broker_tiers=((10,2.),(100000,1.)),source='test'))
    r=simulate(s,b,conf,f);x=r['fills'];assert len(x)>0
    for day,g in x.groupby('day'):
        v=g.qty.abs().sum();assert (g.daily_contract_volume==v).all();assert np.isclose(g.tier_fee.sum(),v*(2 if v<=10 else 1))
    assert r['manifest']['costs']['funding']==r['funding'].amount.sum()

def test_holdout_coefficient_frozen():
    s,a,b,f,c,test,h,*_=demo();z=aligned(s,a,b,'BBO','BBO',h);_,_,_,m=transfer_diagnostics(z,test);z.loc[z.session>=test,'future_return_bps']+=1e6;_,_,_,m2=transfer_diagnostics(z,test);assert m['coefficient']==m2['coefficient']

def test_workflow_smoke(tmp_path):
    d=demo();r=run_execution(d,tmp_path/'execution');assert len(r)==4;assert (tmp_path/'execution/test/A_stock/fills.csv').is_file();m,*_=run_diagnostics(d,tmp_path/'diag');assert m['fit_period']=='development';assert (tmp_path/'diag/transfer_manifest.json').is_file()

def test_proxy_explicit_and_margin_unverified():
    s,a,b,f,c,*_=demo();p=b.assign(price=(b.ask+b.bid)/2);conf=replace(c[1],execution_mode='TRADE_PROXY',size_units_verified=False,instrument_spec=replace(c[1].instrument_spec,margin_per_contract=None));r=simulate(s,p,conf);assert r['fills'].empty and 'MARGIN_UNVERIFIED' in set(r['attempts'].status);assert 'PROXY' in r['manifest']['limitations'][0]

def test_empty_book_invalidates_previous_quote():
    from research.cross_market.mark_1.capture_bbo import parse_book
    t=1796097600000000000;d=dict(existing=False,ms_timestamp=t//1000000,bids=[dict(price=100.,volume=10)],asks=[dict(price=100.01,volume=20)])
    a=parse_book(d,t+20_000_000,10_000_000);d['ms_timestamp']+=1000;d['asks']=[];b=parse_book(d,t+NS+20_000_000,10_000_000)
    q=Quotes(pd.DataFrame([a,b]),'BBO');assert q.at(a['session'],t+NS//2) is not None;assert q.at(a['session'],t+2*NS) is None

def test_prepare_sber_preserves_protocol_and_original(tmp_path):
    import nbformat as n
    from research.cross_market.mark_1.prepare_sber import prepare
    p=tmp_path/'research/tradeflow/mark_6/order_flow_mark_6.4.ipynb';p.parent.mkdir(parents=True)
    code="TICKER='ROSN' # exactly one ticker per run\nDATA=ROOT/'data/realtime'; OUT=ROOT/'research/tradeflow/mark_6/outputs/mark_6_4'/TICKER; OUT.mkdir(parents=True,exist_ok=True)\nSEED=13; TRIALS=100\nFRESH_TEST_START=None # comment\n"
    n.write(n.v4.new_notebook(cells=[n.v4.new_code_cell(code),n.v4.new_code_cell('original_model_fit()')]),p);raw=p.read_bytes();d=prepare(tmp_path,'2026-12-01');out=n.read(d,as_version=4);assert p.read_bytes()==raw and "TICKER='SBER'" in out.cells[1].source and 'SEED=13; TRIALS=100' in out.cells[1].source and out.cells[2].source=='original_model_fit()' and 'bundles/SBER' in out.cells[-1].source
