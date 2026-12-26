"""Frozen stock forecasts, original stock reference policy, no fitting or broker calls."""
from src.tradeflow import session_clock as clock
from pathlib import Path
import argparse,json,hashlib
import pandas as pd
import numpy as np
from .core import NS,int_ns

def build(root,ticker,bundle,start,end,out,delay_ms=50,buffer_ms=500):
    from src.agents.executor.bundle import Bundle
    from src.agents.executor.features import normalize,merge,reference
    from src.agents.executor.market_data import _trade_input
    from src.agents.executor.strategy import Strategy
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if ticker not in ('GAZP','SBER') or delay_ms<0 or buffer_ms<0:raise ValueError('Bad config')
    b=Bundle(Path(bundle),offline=True);assert b.meta['ticker']==ticker
    files=sorted((root/'data/realtime'/ticker).glob('*/trades.parquet'))
    if not files:raise FileNotFoundError('Local stock history required')
    parts={};source=[]
    # Align on actual Moscow dates, including files with cross-folder records.
    for p in files:
        if p.parent.name>end:break
        z=normalize(_trade_input(pd.read_parquet(p)))
        for day,g in z.groupby('day'):
            if day<=end:parts.setdefault(day,[]).append(g)
        source.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    dates=sorted(parts);prior=[d for d in dates if d<start];hist=[];warm_dates=[]
    for d in reversed(prior):
        ref=reference(merge(parts[d]))
        if not ref.empty:hist.insert(0,ref);warm_dates.insert(0,d)
        if len(hist)==5:break
    if len(hist)!=5:raise ValueError('Need five previous completed usable sessions')
    plans={}; st=Strategy(b,hist,1e6,capture=True,offline_plans=plans);selected=[d for d in dates if start<=d<=end]
    if not selected:raise ValueError('No requested days')
    for day in selected:
        z=merge(parts[day])
        plans[day]=clock.plan(day,z.t.to_numpy(),z.price.to_numpy())
        # Include the observed exit and keep the full tape for previous-day features.
        for i in range(0,len(z),4096):st.push(z.iloc[i:i+4096],True,-1)
    st.finish_replay();pred=pd.DataFrame(st.predictions);tr=pd.DataFrame(st.trace)
    if pred.empty or tr.empty:raise RuntimeError('No eligible frozen model signals')
    matrix=pd.DataFrame(np.stack(pred.matrix),columns=['feature_'+x for x in b.names]);pred=pd.concat([pred.drop(columns=['matrix','base']),matrix],axis=1)
    tr=tr.merge(pred[['ts','p_down','p_flat','p_up','mu_bps']],on='ts',validate='one_to_one').rename(columns={'ts':'signal_ns'})
    tr['session']=pd.to_datetime(tr.signal_ns,unit='ns',utc=True).dt.tz_convert('Europe/Moscow').dt.strftime('%Y-%m-%d')
    tr['close_ns']=[plans[d].at for d in tr.session]
    # Historical reference eligibility depends on the later group; the target is
    # not observable until that group is closed. Never fill at reference entry price.
    tr['available_ns']=tr.entry_ts.astype('int64')//NS*NS+NS+round((delay_ms+buffer_ms)*1e6)
    tr['confidence']=tr.p_up.sub(tr.p_down).abs();tr.to_csv(out/'targets.csv',index=False);pred.to_csv(out/'forecasts.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(session_contract=clock.contract(),targets_sha256=clock.digest(out/'targets.csv'),ticker=ticker,bundle=str(bundle),model_sha256=b.meta['model_sha256'],source=source,warm_dates=warm_dates,days=selected,available_time='assumed floor group end + resequencing + delivery; not actual arrival',delay_ms=delay_ms,buffer_ms=buffer_ms,reference_policy=b.meta['policy'],reference_pnl=st.reference.equity-1e6,reference_is_not_executable=True),indent=2),encoding='utf-8');return tr

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--ticker',required=True);p.add_argument('--bundle',required=True);p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--out',required=True);p.add_argument('--delay-ms',type=float,default=50);p.add_argument('--buffer-ms',type=float,default=500);a=p.parse_args();build(a.root,a.ticker,a.bundle,a.start,a.end,a.out,a.delay_ms,a.buffer_ms)
