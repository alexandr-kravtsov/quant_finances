"""Offline comparison against original cached forecasts and execution core.
Run from repository root with original checkpoint and forecasts still present.
Never trains or calls any API. Reports first mismatch and fails loudly.
"""
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from .bundle import Bundle
from .features import reference, decision_indices, arrays, window_features, CLUSTER_COLS, ORDER
from .strategy import Strategy
from .policy import Reference, Policy, Forecast


def raw_frame(path,day):
    with np.load(path,allow_pickle=False) as a:
        t,p,q,s=(a[k] for k in ('t','p','q','s'))
    # The canonical research NPZ omits trade IDs; row order is authoritative.
    return pd.DataFrame(dict(day=day,t=t,tradeno=np.arange(len(t),dtype=np.int64),price=p,quantity=q,s=s))

def check(name,got,want,ts=None,rtol=1e-6,atol=1e-7):
    a,b=np.atleast_1d(got),np.atleast_1d(want)
    if a.shape!=b.shape:raise AssertionError(f'{name}: shape {a.shape} vs {b.shape}')
    ok=np.isclose(a,b,rtol=rtol,atol=atol,equal_nan=True)
    if not ok.all():
        i=tuple(np.argwhere(~ok)[0]); raise AssertionError(f'{name}: first mismatch index={i}, ts={ts[i[0]] if ts is not None else None}, got={a[i]}, expected={b[i]}')

def run(root,ticker,chunk=4096):
    root=Path(root); b=Bundle(root/'models/mark_6'/ticker/f'{ticker}_strategy.json'); m=b.meta
    out=root/'research/tradeflow/mark_6/outputs/mark_6_4'/ticker; ck=out/'checkpoints'/m['run_id']; raw=ck/'raw'
    D=pd.read_parquet(ck/'base.parquet'); F=pd.read_parquet(out/'local_forecasts.parquet'); F=F[(F.window==b.w)&(F.h==b.h)&(F.run_id==m['run_id'])].copy()
    if 'model' in F:F=F[F.model.eq('catboost')]
    if 'flow' in F:F=F[F.flow.eq(True)]
    F=F.sort_values('ts'); assert not F.duplicated('ts').any() and len(F)>0
    spec=importlib.util.spec_from_file_location('reference_mark6',root/'research/tradeflow/mark_6/execution_core_mark_6_4.py'); core=importlib.util.module_from_spec(spec); spec.loader.exec_module(core); core.self_test()
    history=[]; count=0; totals={}; actual=[]; expected=[]
    for path in sorted(raw.glob(f'{ticker}_*.npz')):
        day=path.stem[len(ticker)+1:]; z=raw_frame(path,day); ref=reference(z); wanted=F[F.day.eq(day)]
        if len(wanted) and history:
            # Notebook permits <5 sessions at the very beginning; for historical
            # parity only, repeat no observations: use available history as-is.
            # Strategy constructor's live guard is bypassed with explicitly empty refs.
            hist=[pd.DataFrame(columns=['tfi','activity','move'],dtype='float32')]*(5-len(history))+history[-5:]
            strat=Strategy(b,hist,1e6,capture=True)
            for i in range(0,len(z),chunk):strat.push(z.iloc[i:i+chunk],True,-1)
            strat.finish_replay(); pred=pd.DataFrame(strat.predictions)
            if pred.empty:raise AssertionError(f'{day}: no predictions')
            ts=wanted.ts.to_numpy(dtype='datetime64[ns]').astype('int64'); np.testing.assert_array_equal(pred.ts.to_numpy(),ts)
            for col in ['price','p_down','p_flat','p_up','mu_bps']:check(day+' '+col,pred[col],wanted[col],ts)
            base=D[D.day.eq(day)].sort_values('ts'); np.testing.assert_array_equal(base.ts.to_numpy(dtype='datetime64[ns]').astype('int64'),ts)
            check(day+' clusters',pred[['kmeans','dbscan']],base[['kmeans','dbscan']],ts,rtol=0,atol=0)
            t,p,q,s=arrays(z); ix=np.searchsorted(t,ts,side='right')-1
            w=window_features(t,p,q,s,b.w,ix)[ORDER].to_numpy(dtype=np.float32)
            matrix=np.column_stack([w,base[CLUSTER_COLS].to_numpy(dtype=np.float32),*[(base.kmeans==k).to_numpy(dtype=np.float32) for k in m['preprocessing']['k_values']],*[(base.dbscan==k).to_numpy(dtype=np.float32) for k in m['preprocessing']['db_values']]])
            check(day+' feature matrix',np.stack(pred.matrix),matrix,ts)
            prep,diag=core.prepare(wanted,max_wait=m['max_entry_wait_seconds']); r,*_=core.simulate(prep,m['policy'],scale=m['signal_scale'],cost=m['research_roundtrip_bps'],**m['policy_params']); rr=strat.reference
            check(day+' eligible_count',len(strat.trace),diag['eligible_events'],rtol=0,atol=0)
            # Core.prepare drops final timestamp; compare exact entry times/price.
            valid=(wanted.entry_ts>wanted.ts)&((wanted.entry_ts-wanted.ts).dt.total_seconds()<=m['max_entry_wait_seconds'])&(wanted.entry_ts<wanted.session_end)&np.isfinite(wanted.entry_price)&wanted.entry_price.gt(0)&np.isfinite(wanted.last_price)&wanted.last_price.gt(0)
            qf=wanted[valid].sort_values(['entry_ts','ts']).drop_duplicates('entry_ts',keep='last'); tr=pd.DataFrame(strat.trace)
            if len(qf):
                np.testing.assert_array_equal(tr.entry_ts,qf.entry_ts.to_numpy(dtype='datetime64[ns]').astype('int64'));check(day+' entry price',tr.entry_price,qf.entry_price,rtol=0,atol=0)
            for name,a0,b0 in [('return',rr.equity/1e6-1,r['total_return']),('fees',rr.fees,r['fees']),('gross',rr.gross,r['gross']),('fills',rr.fills,r['fills']),('episodes',rr.episodes,r['episodes'])]:check(day+' '+name,[a0],[b0],rtol=1e-8,atol=1e-7)
            count+=len(pred); print(f'{ticker} {day}: {len(pred)} forecasts, {len(strat.trace)} eligible, PASS',flush=True)
        if not ref.empty:history.append(ref); history=history[-5:]
    if count!=len(F):raise AssertionError(f'Forecast coverage mismatch {count}/{len(F)}')
    print(f'{ticker}: {count} forecasts matched. Separate integer-lot paper execution intentionally differs.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ticker',required=True);p.add_argument('--root',default='.');p.add_argument('--chunk',type=int,default=4096);a=p.parse_args();run(a.root,a.ticker,a.chunk)
