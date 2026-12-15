"""Read-only Mark 6.4 contract. Never run or refit the directional notebook."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np
import pandas as pd

PERIODS = ('train','validation_a','validation_b','test')
TICKERS = ('GAZP','ROSN','SMLT','VTBR','YDEX')
COSTS = (0.,2.,4.,6.,8.,12.)  # round-trip bps, exactly as original core
COST = 6.
NS = 1_000_000_000
NAT = np.iinfo(np.int64).min

def project_root(here=None):
    p=Path(here or Path.cwd()).expanduser().resolve()
    candidates=[p,*p.parents,Path.cwd().resolve(),*Path.cwd().resolve().parents]
    if os.environ.get('JERICHON_PROJECT_ROOT'):
        candidates.insert(0,Path(os.environ['JERICHON_PROJECT_ROOT']).expanduser().resolve())
    for r in dict.fromkeys(candidates):
        if (r/'research/tradeflow/mark_6/execution_core_mark_6_4.py').is_file():
            if str(r) not in sys.path: sys.path.insert(0,str(r))
            return r
    raise FileNotFoundError('Корень JERICHON не найден: запустите внутри репозитория или задайте JERICHON_PROJECT_ROOT.')

def sha(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def ns(s):
    return pd.to_datetime(s,utc=True).to_numpy(dtype='datetime64[ns]').astype('int64')

def load_bundle(root,ticker):
    from research.tradeflow.mark_6 import execution_core_mark_6_4 as core
    root=Path(root); ticker=ticker.upper(); folder=root/'research/tradeflow/mark_6/outputs/mark_6_4'/ticker
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['ticker']==ticker
    selected=next((x for x in manifest['scales'] if x['trial']==manifest['selected_trial']),None)
    if selected is None: raise ValueError(f'{ticker}: FLAT selected; no active frozen baseline')
    modeldir=root/'models/mark_6'/ticker
    meta=json.loads((modeldir/f'{ticker}_strategy.json').read_text(encoding='utf-8'))
    for k,v in [('run_id',manifest['run_id']),('ticker',ticker),('window_trades',selected['window']),('horizon_seconds',selected['h']),('policy',selected['mode']),('policy_params',selected['params'])]:
        if meta[k]!=v: raise ValueError(f'{ticker}: manifest/model mismatch {k}: {meta[k]} vs {v}')
    np.testing.assert_allclose(meta['signal_scale'],selected['scale'],rtol=0,atol=1e-12)
    assert meta['mark']=='6.4' and meta['class_order']==['down','flat','up']
    assert float(meta['research_roundtrip_bps'])==COST
    modelpath=modeldir/meta['model_file']
    if modelpath.is_file() and meta.get('model_sha256') and sha(modelpath)!=meta['model_sha256']:
        raise ValueError(f'{ticker}: compact model SHA mismatch')
    p=folder/'local_forecasts.parquet'
    if not p.is_file(): raise FileNotFoundError(f'{p}: локальный frozen forecast отсутствует. Восстановите файл исходного run_id={manifest["run_id"]}; не запускайте новый Optuna и не заменяйте прогнозы другой моделью.')
    f=pd.read_parquet(p)
    required={'ticker','day','ts','price','entry_ts','entry_price','session_end','last_price','period','p_down','p_flat','p_up','mu_bps','h','window','run_id'}
    if not required<=set(f): raise ValueError(f'Missing forecast fields: {required-set(f)}')
    assert f.run_id.eq(manifest['run_id']).all() and f.ticker.eq(ticker).all()
    f=f[f.window.eq(selected['window'])&f.h.eq(selected['h'])].copy()
    for c in ('ts','entry_ts','session_end'): f[c]=pd.to_datetime(f[c],utc=True)
    f['day']=f.day.astype(str); f=f.sort_values(['day','ts']).reset_index(drop=True)
    assert len(f) and not f.duplicated(['period','ts']).any() and set(f.period)==set(PERIODS)
    assert np.isfinite(f[['p_down','p_flat','p_up','mu_bps']]).all().all()
    assert (f[['p_down','p_flat','p_up']]>=0).all().all() and (f[['p_down','p_flat','p_up']]<=1).all().all()
    np.testing.assert_allclose(f[['p_down','p_flat','p_up']].sum(axis=1),1,atol=1e-6)
    metrics=pd.read_csv(folder/'metrics.csv'); daily=pd.read_csv(folder/'daily_equity.csv',dtype={'day':str})
    wait=float(manifest['max_entry_wait']); assert wait==float(meta['max_entry_wait_seconds'])
    refs=metrics[metrics.configuration.eq(selected['name'])&metrics.cost.eq(COST)&metrics.max_entry_wait.eq(wait)]
    dates={}
    for period in PERIODS:
        d=daily[daily.configuration.eq(selected['name'])&daily.period.eq(period)&daily.cost.eq(COST)&daily.max_entry_wait.eq(wait)].sort_values('day')
        if d.empty: raise ValueError(f'{ticker}: missing baseline dates for {period}')
        assert d.day.is_unique and set(f.loc[f.period.eq(period),'day'])<=set(d.day)
        dates[period]=d.day.tolist()
    assert all(dates[a][-1]<dates[b][0] for a,b in zip(PERIODS[:-1],PERIODS[1:]))
    dates['validation']=dates['validation_a']+dates['validation_b']
    ck=folder/'checkpoints'/manifest['run_id']
    # Optional causal regime fields from original frozen checkpoint, not recomputed on Test.
    bp=ck/'base.parquet'
    if bp.is_file():
        b=pd.read_parquet(bp,columns=['ts','regime','kmeans','dbscan']); b.ts=pd.to_datetime(b.ts,utc=True)
        assert b.ts.is_unique
        f=f.merge(b,on='ts',how='left',validate='one_to_one')
    else:
        for c in ('regime','kmeans','dbscan'): f[c]=np.nan
    return dict(root=root,ticker=ticker,folder=folder,manifest=manifest,meta=meta,cfg=selected,forecasts=f,dates=dates,refs=refs,daily_ref=daily,ck=ck,wait=wait,core=core,forecast_sha=sha(p))

def part(b,period):
    f=b['forecasts']; return f[f.period.isin(['validation_a','validation_b']) if period=='validation' else f.period.eq(period)].copy()

def eligible(f,wait):
    q=f.sort_values(['day','ts']).copy(); delay=(q.entry_ts-q.ts).dt.total_seconds()
    valid=(delay>0)&(delay<=wait)&q.entry_ts.lt(q.session_end)&np.isfinite(q.entry_price)&q.entry_price.gt(0)&np.isfinite(q.last_price)&q.last_price.gt(0)
    return q.loc[valid].sort_values(['day','entry_ts','ts']).drop_duplicates(['day','entry_ts'],keep='last').reset_index(drop=True)

def raw_day(b,day):
    p=b['ck']/'raw'/f'{b["ticker"]}_{day}.npz'
    if not p.is_file(): raise FileNotFoundError(f'{p}: нужен исходный canonical raw checkpoint Mark 6.4 для точных targets. Не заменяйте другой историей.')
    with np.load(p,allow_pickle=False) as a: t,px,qty,s=(a[k] for k in ('t','p','q','s'))
    assert len(t)>0 and np.all(np.diff(t)>=0) and np.isfinite(px).all() and (px>0).all()
    return t.astype(np.int64),px.astype(float),qty,s

def output(b):
    p=b['root']/'research/volatility/mark_2/results'/b['ticker']/b['manifest']['run_id']; p.mkdir(parents=True,exist_ok=True); return p

def fingerprint(b):
    return dict(run_id=b['manifest']['run_id'],ticker=b['ticker'],forecast_sha256=b['forecast_sha'],core_sha256=sha(b['root']/'research/tradeflow/mark_6/execution_core_mark_6_4.py'),h=b['cfg']['h'],window=b['cfg']['window'],policy=b['cfg']['mode'])
