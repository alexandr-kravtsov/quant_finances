"""Offline parity on trusted local exports and trade history. No network or orders.
Common-ID parity isolates timestamp mapping; full-tape comparisons expose coverage differences.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from .features import NS,merge,normalize,reference,thresholds
from .strategy import Strategy
from .bundle import Bundle
from .market_data import _trade_input
from .alor_tape import model_rows
from live.mark6_alor_verify import read_cache
from live.mark6_alor_probe import COLS


def canonical(x,mode):
    z=x[COLS].copy()
    if mode=='floor_second':z['t']=z.t.astype('int64')//NS*NS
    elif mode!='native':raise ValueError(mode)
    return merge([z])


from src.tradeflow import session_clock as clock
def evaluate(b,history,z,sealed=False,chunk=4096):
    if len(z)==0 or z.day.nunique()!=1:raise ValueError('One nonempty calendar day required')
    day=z.day.iloc[0]
    s=Strategy(b,history,1e6,capture=True,offline_plans={day:clock.plan(day,z.t.to_numpy(),z.price.to_numpy())})
    if sealed:
        last=z.t.iloc[-1];done=z[z.t<last]
        # Batches may contain many groups; never split a timestamp group.
        start=0
        while start<len(done):
            end=min(start+chunk,len(done))
            if end<len(done):end=int(np.searchsorted(done.t.to_numpy(),done.t.iloc[end-1],side='right'))
            s.push_complete(done.iloc[start:end],True,-1);start=end
        if s.day is None:s.new_day(z.day.iloc[0])
        # The clock alone determines eligibility, including the final timestamp.
        s._consume(z[z.t==last],True,-1)
    else:
        for start in range(0,len(z),chunk):s.push(z.iloc[start:start+chunk],True,-1)
    s.finish_replay()
    pred=pd.DataFrame(s.predictions);pc,ac,*_=thresholds(history)
    if len(pred):
        pred['regime']=[2*int(abs(r.tfi)>=pc)+int(r.activity>=ac) for r in pred.base]
        names=getattr(b,'names',[f'f{i}' for i in range(len(pred.matrix.iloc[0]))]);mat=pd.DataFrame(np.stack(pred.matrix),columns=names)
        pred=pd.concat([pred.drop(columns=['matrix','base']),mat.add_prefix('feature_')],axis=1)
    tr=pd.DataFrame(s.trace)
    r=s.reference
    metrics=dict(forecasts=len(pred),eligible=len(tr),fills=r.fills,episodes=r.episodes,pnl=r.equity-1e6,fees=r.fees,gross=r.gross)
    if len(tr):
        previous=tr.target.shift(fill_value=0.);tr['reference_fill']=abs(tr.target-previous)>1e-12
        tr['reference_episode_end']=(previous!=0)&((tr.target==0)|(previous*tr.target<0))
    return pred,tr,metrics


def comparison(a,b):
    ap,at,am=a;bp,bt,bm=b;out={'left':am,'right':bm,'prediction_ts_equal':False,'feature_vectors_equal':False,'probabilities_equal':False,'regime_labels_equal':False,'mu_equal':False,'target_and_reference_trace_equal':False,'reference_metrics_equal':False}
    if ap.empty or bp.empty:return out
    ts=np.array_equal(ap.ts,bp.ts);out['prediction_ts_equal']=bool(ts)
    def equals(x,y,cols):
        if not len(cols) or len(x)!=len(y):return False
        return bool(np.allclose(x[cols].to_numpy(float),y[cols].to_numpy(float),rtol=1e-6,atol=1e-7,equal_nan=True))
    common=ap.merge(bp,on='ts',suffixes=('_a','_b'));out['common_decisions']=len(common)
    out['feature_vectors_equal']=ts and equals(ap,bp,[c for c in ap if c.startswith('feature_')]);out['probabilities_equal']=ts and equals(ap,bp,['p_down','p_flat','p_up']);out['regime_labels_equal']=ts and equals(ap,bp,['regime','kmeans','dbscan']);out['mu_equal']=ts and equals(ap,bp,['mu_bps'])
    out['target_and_reference_trace_equal']=len(at)==len(bt) and (len(at)==0 or (np.array_equal(at[['ts','entry_ts']].to_numpy(),bt[['ts','entry_ts']].to_numpy()) and equals(at,bt,['entry_price','target','qty','equity','fees'])))
    out['reference_metrics_equal']=all(np.isclose(am[k],bm[k],rtol=1e-8,atol=1e-7) for k in am)
    return out


def local(root,ticker,day):
    p=root/'data/realtime'/ticker/day/'trades.parquet'
    z=normalize(_trade_input(pd.read_parquet(p)));return z[z.day==day].copy()


def run(root,ticker,day,alor_path,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    b=Bundle(clock.model6(root,ticker),offline=True)
    hist=[];dates=[]
    for p in sorted((root/'data/realtime'/ticker).glob('*/trades.parquet'),reverse=True):
        d=p.parent.name
        if d>=day:continue
        r=reference(local(root,ticker,d))
        if not r.empty:hist.insert(0,r);dates.insert(0,d)
        if len(hist)==5:break
    if len(hist)!=5:raise ValueError('Need five previous usable local sessions')
    m=canonical(local(root,ticker,day),'native');a=canonical(read_cache(alor_path,ticker,day),'native');af=canonical(a,'floor_second')
    if m.empty or a.empty:raise ValueError('Missing trade history')
    ids=set(m.tradeno)&set(a.tradeno);mm=m[m.tradeno.isin(ids)].reset_index(drop=True);aa=af[af.tradeno.isin(ids)].reset_index(drop=True)
    raw_equal=bool(mm.equals(aa))
    # pandas dtype differences are not economic differences; compare exact integer keys and values separately.
    raw_equal=len(mm)==len(aa) and all(np.array_equal(mm[c].to_numpy(),aa[c].to_numpy()) for c in COLS)
    modes={'moex_full':m,'alor_floor_full':af,'alor_native_full':a,'moex_common':mm,'alor_floor_common':aa}
    results={k:evaluate(b,hist,z,sealed=k.startswith('alor')) for k,z in modes.items()}
    ordinary=evaluate(b,hist,mm,sealed=False);transport=evaluate(b,hist,mm,sealed=True)
    report=dict(ticker=ticker,day=day,history_dates=dates,warmup='same five local MOEX sessions for all comparisons (isolates feed)',model_sha256=b.meta['model_sha256'],alor_file=str(alor_path),moex_rows=len(m),alor_rows=len(a),common_ids=len(ids),raw_common_floor_equal=raw_equal,full_id_coverage=len(ids)==len(a)==len(m),transport=comparison(ordinary,transport),common_floor=comparison(results['moex_common'],results['alor_floor_common']),full_floor=comparison(results['moex_full'],results['alor_floor_full']),native_vs_floor=comparison(results['alor_native_full'],results['alor_floor_full']),note='Reference only; full-session coverage not certified. Real Golden Replay against notebook checkpoints: python -m src.agents.executor.replay --ticker '+ticker)
    for k,(p,t,_) in results.items():p.to_csv(out/(k+'_forecasts.csv'),index=False);t.to_csv(out/(k+'_reference.csv'),index=False)
    (out/'parity.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--ticker',required=True);p.add_argument('--day',required=True);p.add_argument('--alor',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(run(a.root,a.ticker,a.day,a.alor,a.out),ensure_ascii=False,indent=2))
