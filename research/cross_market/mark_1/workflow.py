"""Notebook entrypoints. Demo is synthetic, real mode requires explicit files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .core import NS,Config,CostModel,InstrumentSpec,simulate,save_result,prepare_quotes,targets_frame
from .diagnostics import aligned,transfer_diagnostics

def demo():
    rows=[];stock=[];future=[];fund=[]
    for k,d in enumerate(['2026-11-25','2026-11-26','2026-11-27','2026-12-01']):
        base=pd.Timestamp(d+' 12:00',tz='Europe/Moscow').value;close=base+120*NS
        for i in range(121):
            t=base+i*NS;p=round(100+.02*i+.15*np.sin(i/5+k),2);f=round(p+.15+.04*np.cos(i/4),2)
            for dest,px in [(stock,p),(future,f)]:dest.append(dict(session=d,event_ns=t,available_ns=t+20_000_000,bid=round(px-.01,2),ask=round(px+.01,2),bid_size=1000,ask_size=1000,settlement_basis_price=px))
            if i>=5 and i<110 and i%5==0:
                target=[1.,.5,0.,-1.,0.][(i//5)%5];rows.append(dict(session=d,signal_ns=t,available_ns=t+1_500_000_000,close_ns=close,target=target,mu_bps=float(2*np.cos(i/5)),confidence=float(.3+.2*np.sin(i/8))))
        fund.append(dict(session=d,event_ns=base+60*NS,cash_per_long_contract=-.5))
    cfg=[]
    for ticker,kind,mul in [('GAZP','stock',10),('GAZPF','perpetual',100)]:
        cfg.append(Config('GAZP',ticker,'SYNTHETIC','NONE','SYNTHETIC','BBO',InstrumentSpec(ticker,mul,.01,.01*mul,kind,True,2000 if kind=='perpetual' else None),CostModel(broker_bps=4 if kind=='stock' else 0,exchange_bps=2 if kind=='stock' else 3,broker_tiers=((100,1.2),(10000000,.85)) if kind=='perpetual' else (),source='SYNTHETIC COST SCENARIO'),nominal_budget=100000,cash_collateral=100000,size_units_verified=True,funding_verified=True))
    return pd.DataFrame(rows),pd.DataFrame(stock),pd.DataFrame(future),pd.DataFrame(fund),cfg,'2026-12-01',15,[]

def load_config(path):
    import datetime
    path=Path(path);raw=json.loads(path.read_text(encoding='utf-8'));base=path.parent
    def read(p):
        p=base/p
        if p.suffix=='.parquet':return pd.read_parquet(p)
        return pd.read_csv(p,dtype={c:'Int64' for c in ['event_ns','available_ns','signal_ns','close_ns']})
    def make(x):
        x=x.copy();x['instrument_spec']=InstrumentSpec(**x['instrument_spec']);x['cost_model']=CostModel(**x['cost_model']);return Config(**x)
    datetime.date.fromisoformat(raw['test_start'])
    a,b=make(raw['stock_config']),make(raw['future_config'])
    if a.signal_ticker!=b.signal_ticker or a.model_bundle!=b.model_bundle or a.nominal_budget!=b.nominal_budget or a.execution_ticker!=a.signal_ticker or b.execution_ticker!=b.signal_ticker+'F':raise ValueError('A/B not comparable')
    if any(x.cost_model.source in ('','UNVERIFIED_SCENARIO') for x in (a,b)):raise ValueError('Supply tariff source and account scenario')
    target_file=base/raw['signals']
    if target_file.name=='targets.csv' or 'mark_6' in str(a.model_bundle):
        from src.tradeflow import session_clock as clock
        proof=json.loads(target_file.with_name('manifest.json').read_text(encoding='utf-8'))
        clock.require(proof,target_file)
        if proof['targets_sha256']!=clock.digest(target_file) or proof['ticker']!=a.signal_ticker:
            raise ValueError('Несовпадение источника сигналов')
    keys=['signals','stock_quotes','future_quotes'];fund=read(raw['funding']) if raw.get('funding') else None
    if b.funding_verified and fund is None:raise ValueError('Verified funding requires file, including explicit zero events')
    inputs=[path]+[base/raw[k] for k in keys]+([base/raw['funding']] if raw.get('funding') else [])
    return *(read(raw[k]) for k in keys),fund,[a,b],raw['test_start'],float(raw['horizon_s']),inputs

def run_alignment(data,out):
    s,a,b,f,cfg,test,h,inputs=data;out=Path(out);out.mkdir(parents=True,exist_ok=True)
    x=aligned(s,a,b,cfg[0].execution_mode,cfg[1].execution_mode,h, min(cfg[0].quote_age_s,cfg[1].quote_age_s));x.to_csv(out/'alignment.csv',index=False)
    report=dict(signal_rows=len(s),stock_quote_rows=len(a),future_quote_rows=len(b),aligned_rows=len(x),test_start=test,horizon_s=h,configs=[dict(ticker=c.execution_ticker,mode=c.execution_mode,nominal_budget=c.nominal_budget,source=c.cost_model.source) for c in cfg]);(out/'alignment_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8');return x,report

def run_execution(data,out):
    s,a,b,f,cfg,test,h,inputs=data;out=Path(out);results={}
    # Independent portfolios start at same nominal budget in each holdout partition.
    for period,mask in [('development',s.session.astype(str)<test),('test',s.session.astype(str)>=test)]:
        if not mask.any():raise ValueError('Missing '+period+' signals')
        for leg,quotes,conf,funding in [('A_stock',a,cfg[0],None),('B_future',b,cfg[1],f)]:
            sessions=set(s.loc[mask,'session']);fq=None if funding is None else funding[funding.session.isin(sessions)]
            r=simulate(s.loc[mask],quotes[quotes.session.isin(sessions)],conf,fq);results[(period,leg)]=save_result(r,out/period/leg,inputs)
    comparison=pd.DataFrame([dict(period=k[0],leg=k[1],status=v['status'],equity=v['final_marked_equity'],fills=v['fill_count'],fill_rate=v['fill_rate'],**v['costs']) for k,v in results.items()]);comparison.to_csv(out/'comparison.csv',index=False);return comparison

def run_diagnostics(data,out):
    out=Path(out);x,_=run_alignment(data,out);z,b,l,m=transfer_diagnostics(x,data[5]);z.to_csv(out/'transfer.csv',index=False);b.to_csv(out/'confidence.csv',index=False);l.to_csv(out/'lead_lag.csv',index=False);(out/'transfer_manifest.json').write_text(json.dumps(m,indent=2),encoding='utf-8');return m,b,l
