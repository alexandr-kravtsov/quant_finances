"""Audit a recorded Mark6 PAPER run; no API, no orders, no training.
Default: compare recorded forecast events with the original research core.
--recompute additionally reproduces the logged events from raw batches + frozen export.
"""
from src.tradeflow import session_clock as clock
from collections import Counter
from pathlib import Path
import argparse
import importlib.util
import json
import numpy as np
import pandas as pd
from live.mark6_history import read_events


def load_journal(path):
    start=None; decisions=[]; batches=[]; fills=[]; retries=0; last={}
    for r in read_events(path):
        kind=r.get('kind')
        if kind=='session_start':
            if start is not None:raise ValueError('Multiple session_start records; use one ticker/run journal')
            start=r
        elif kind=='decision':decisions.append(r)
        elif kind=='paper_fill':fills.append(r)
        elif kind=='tape_retry':retries+=1
        elif kind=='raw_batch':
            if r.get('columns')!=['day','t','tradeno','price','quantity','s']:
                raise ValueError('Unsupported raw batch schema')
            for row in r['rows']:
                day,t,trade,p,q,side=row
                last[day]=(int(t),float(p))
            batches.append(r)
    if start is None:raise ValueError('No session_start metadata in this journal')
    return start,decisions,batches,fills,retries,last


def compare_raw(root,start,decisions,batches):
    from src.agents.executor.bundle import Bundle
    from src.agents.executor.strategy import Strategy
    ticker=start['ticker']; m=start['model']
    b=Bundle(Path(root)/'models/mark_6'/ticker/f'{ticker}_strategy.json')
    if b.meta!=m:raise ValueError('Current frozen export differs from the journal metadata; use matching export')
    hist=[pd.DataFrame(h['data'],columns=h['columns'],dtype='float32') for h in start['history_refs']]
    strategy=Strategy(b,hist,float(start['capital']))
    i=0
    for batch in batches:
        z=pd.DataFrame(batch['rows'],columns=batch['columns'])
        push=strategy.push_complete if batch.get('complete_groups',False) else strategy.push
        for f,et,p,target in push(z,bool(batch['armed']),int(batch['cutover_ns'])):
            if i>=len(decisions):raise AssertionError(f'Additional replay decision at {f.ts}')
            d=decisions[i]
            if int(pd.Timestamp(d['ts']).value)!=int(f.ts) or int(pd.Timestamp(d['entry_ts']).value)!=int(et):
                raise AssertionError(f'Decision timestamp mismatch at row {i}: {d["ts"]}, {f.ts}')
            np.testing.assert_allclose([f.down,f.flat,f.up,f.mu,p,target],
                [d['p_down'],d['p_flat'],d['p_up'],d['mu_bps'],d['reference_price'],d['target']],
                rtol=1e-6,atol=1e-7,err_msg=f'Decision {i}: {d["ts"]}')
            i+=1
    if i!=len(decisions):raise AssertionError(f'Logged decisions {len(decisions)} vs raw replay {i}; check interrupted/incomplete journal')
    return i


def core_counts(root,start,decisions,last,batches):
    # Independent reference, never replace a missing close with a last mark.
    if start['model'].get('session_contract')!=clock.contract():
        return dict(status='LEGACY_CONTRACT',total_return=None)
    if not decisions:return {'fills':0,'episodes':0,'eligible_events':0,'total_return':0.}
    m=start['model']; z=pd.DataFrame(decisions)
    z['ts']=pd.to_datetime(z['ts'],utc=True,format='mixed')
    z['entry_ts']=pd.to_datetime(z['entry_ts'],utc=True,format='mixed')
    z['day']=z.ts.dt.tz_convert('Europe/Moscow').dt.strftime('%Y-%m-%d')
    if not set(z.day)<=set(last):raise ValueError('Journal lacks raw batch/session end for some decisions')
    z['entry_price']=z.reference_price; z['h']=m['horizon_seconds']
    grouped={}
    for batch in batches:
        for day,t,trade,p,q,side in batch['rows']:
            grouped.setdefault(day,[]).append((int(t),int(trade),float(p)))
    pieces=[]; missing=[]
    for day,frame in z.groupby('day'):
        rows=sorted(grouped.get(day,[]))
        t=np.array([row[0] for row in rows],dtype=np.int64)
        p=np.array([row[2] for row in rows])
        if not len(t) or clock.resolve(t,p,clock.cutoff_ns(day))<0:
            missing.append(day)
            continue
        if frame.entry_ts.max().value>t[-1]:raise ValueError('Entry past tape end')
        pieces.append(clock.attach(frame.copy(),t,p,day))
    if missing:return dict(status='MISSING_CLOSE',days=missing,total_return=None)
    z=pd.concat(pieces,ignore_index=True)
    core_path=Path(root)/'research/tradeflow/mark_6/execution_core_mark_6_4.py'
    spec=importlib.util.spec_from_file_location('mark6_audit_core',core_path)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    prepared,diag=core.prepare(z,max_wait=m['max_entry_wait_seconds'])
    r,*_=core.simulate(prepared,m['policy'],scale=m['signal_scale'],cost=m['research_roundtrip_bps'],**m['policy_params'])
    return dict(fills=int(r['fills']),episodes=int(r['episodes']),eligible_events=int(diag['eligible_events']),total_return=float(r['total_return']))


def audit(root,path,recompute=False):
    start,decisions,batches,fills,retries,last=load_journal(path)
    resets=[r for r in read_events(path) if r.get('kind')=='recovery_start']
    if resets:
        return dict(ticker=start['ticker'],status='REFERENCE_SEGMENT_RESET_NOT_COMPARABLE',recovery_epochs=len(resets),paper_fills=len(fills),recorded_events=len(decisions),note='Reference epochs require separate replay; do not aggregate into Golden Replay. PAPER fills were not rewritten.')
    status=Counter(d.get('execution_status','UNKNOWN') for d in decisions)
    out=dict(ticker=start['ticker'],run_id=start['model']['run_id'],paper_max_age_seconds=start.get('paper_max_age_seconds',5),
             raw_rows=sum(len(b['rows']) for b in batches),recorded_events=len(decisions),status=dict(status),
             stale_action_checks=sum(d.get('execution_status')=='STALE_SIGNAL' and d.get('would_change_position') is True for d in decisions) if all('would_change_position' in d for d in decisions) else None,
             paper_fills=len(fills),tape_retries=retries,
             core_with_observed_close=core_counts(root,start,decisions,last,batches))
    if recompute:out['raw_replay_matched_events']=compare_raw(root,start,decisions,batches)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('journal',type=Path);p.add_argument('--root',default='.');p.add_argument('--recompute',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.root,a.journal,a.recompute),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
