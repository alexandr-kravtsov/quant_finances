from pathlib import Path
import ast, json, importlib.util
import numpy as np
import pandas as pd
import pytest
from src.agents.executor.features import Window,window_features,Regime,thresholds,reference,normalize,merge,decision_indices,CLUSTER_COLS,NS
from src.agents.executor.policy import Forecast,Policy,Reference
from src.agents.executor.sizing import allocate,whole_lots,PaperPosition
from src.agents.executor.strategy import Strategy

ROOT=Path(__file__).resolve().parents[1]

def sample(n=14000):
    r=np.random.default_rng(42);t=np.cumsum(r.integers(0,200_000_000,n,dtype=np.int64))+pd.Timestamp('2026-11-25 10:00',tz='Europe/Moscow').value
    p=np.exp(np.log(100)+np.cumsum(r.normal(0,.0001,n)));q=r.integers(1,100,n).astype(float);s=r.choice([-1,1],n);return t,p,q,s

@pytest.mark.parametrize('w',[25,685,1265,1625])
@pytest.mark.parametrize('chunk',[17,1024])
def test_rolling_chunk_parity(w,chunk):
    a=sample(4500);expected=window_features(*a,w,np.arange(len(a[0])));state=Window(w)
    got=pd.concat([state.push(*(v[i:i+chunk] for v in a)) for i in range(0,len(a[0]),chunk)],ignore_index=True)
    np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-7,equal_nan=True)

def test_persistence_longer_than_overlap():
    t,p,q,s=sample(2000);s[:]=1;state=Window(25)
    got=pd.concat([state.push(*(v[i:i+101] for v in (t,p,q,s))) for i in range(0,len(t),101)],ignore_index=True)
    assert got.persistence.iloc[-1]==1976

def test_regime_ewma():
    a=sample();ix=decision_indices(a[0]);f=window_features(*a,25,ix);f['ts']=pd.to_datetime(a[0][ix],unit='ns',utc=True);f=f.dropna(subset=['tfi','activity','move']).copy()
    th=thresholds([f[['tfi','activity','move']]]);pc,ac,hi,lo=th
    regime=2*(f.tfi.abs()>=pc).astype('int8')+(f.activity>=ac).astype('int8');f['regime']=regime
    for k in range(3):f[f'share{k}']=(regime==k).astype('float32')
    f['switch']=regime.ne(regime.shift()).astype('float32');f['tfi_25']=f.tfi;f['abs_tfi']=f.tfi.abs();f['log_activity']=np.log1p(f.activity);f['impact_25']=f.impact;f['absorption_rate']=((f.tfi.abs()>=hi)&(f.move.abs()<=lo)).astype('float32');f['persistence_25']=f.persistence
    expected=np.column_stack([f[c[:-4]].ewm(halflife=pd.Timedelta(seconds=60),times=f.ts,adjust=True).mean().astype('float32') for c in CLUSTER_COLS]);state=Regime(th)
    got=np.stack([state.update(row.ts.value,row) for _,row in f.iterrows()]);np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-7)

def test_normalize_same_timestamp_and_conflict():
    z=pd.DataFrame(dict(ts=['2026-12-01 10:00:00']*3,TRADEPRICE=[101,100,100],QUANTITY=[1]*3,BUYSELL=['B','S','S'],TRADENO=[2,1,1]));r=normalize(z)
    assert r.tradeno.tolist()==[1,2]
    z.loc[2,'TRADEPRICE']=102
    with pytest.raises(ValueError):normalize(z)

def test_sizing():
    assert whole_lots(1000,99,1)==10 # floor(1000 / 99) = 10, not 9
    assert whole_lots(1000,99,1,.02)==9
    assert whole_lots(1000,99,10)==1
    assert whole_lots(1000,101,10)==0
    assert allocate(1000,['GAZP','SMLT'])=={'GAZP':500,'SMLT':500}
    book=PaperPosition(1000,10,.0003);book.apply(.25,99,1);assert book.lots==1
    book.apply(.75,99,2);assert len(book.fills)==1
    book.apply(-.25,99,3);assert book.lots==-1 and len(book.fills)==3
    book.apply(0,99,4);assert book.lots==0 and book.equity()==pytest.approx(1000-4*990*.0003)

class FakeBundle:
    w=25;meta={'policy':'reverse','signal_scale':1.,'horizon_seconds':30,'policy_params':{'threshold':.1},'research_roundtrip_bps':6.,'max_entry_wait_seconds':5.}
    def predict(self,f,regime):return np.array([.1,.2,.7]),10.,np.r_[f.to_numpy(),regime][None,:],0,-1

def test_stream_batching_and_warmup():
    from src.tradeflow import session_clock as clock
    t,p,q,s=sample(3000);t[-1]=clock.cutoff_ns('2026-11-25');z=pd.DataFrame(dict(day='2026-11-25',t=t,tradeno=np.arange(len(t)),price=p,quantity=q,s=s));hist=[reference(z)]*5
    def stream(chunk):
        st=Strategy(FakeBundle(),hist,1e6,capture=True)
        for i in range(0,len(z),chunk):st.push(z.iloc[i:i+chunk],True,-1)
        st.finish_replay();return st
    a,b=stream(3000),stream(11);assert [x['ts'] for x in a.predictions]==[x['ts'] for x in b.predictions]
    np.testing.assert_allclose(np.stack([x['matrix'] for x in a.predictions]),np.stack([x['matrix'] for x in b.predictions]),atol=1e-7,rtol=1e-6,equal_nan=True)
    assert [x['entry_ts'] for x in a.trace]==[x['entry_ts'] for x in b.trace]
    assert a.reference.equity==pytest.approx(b.reference.equity)
    c=Strategy(FakeBundle(),hist,1e6,capture=True);c.push(z.iloc[:2000],False);assert c.reference.fills==0 and not c.predictions
    c.push(z.iloc[2000:],True,int(t[1999]));assert all(x['ts']>t[1999] for x in c.predictions)

def test_notebook_source_parity_if_available():
    p=ROOT/'research/tradeflow/mark_6/order_flow_mark_6.4.ipynb'
    if not p.exists():pytest.skip('Original notebook not in this checkout')
    cell=''.join(json.loads(p.read_text(encoding='utf-8'))['cells'][2]['source']);tree=ast.parse(cell);nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('window_features','normalize','merge_day','entry_data','labels','raw_self_test')];ns=dict(np=np,pd=pd,NS=NS,NAT=np.iinfo(np.int64).min,FEATURES=['tfi','count','move','activity','impact','delta','persistence','concentration','vol'],MAX_ENTRY_WAIT=5.,MAX_EXIT_WAIT=5.)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns);ns['raw_self_test']();a=sample(4500);ix=decision_indices(a[0]);
    for w in [25,685,1265,1625]:np.testing.assert_array_equal(window_features(*a,w,ix),ns['window_features'](*a,w,ix))

@pytest.mark.parametrize('mode',['timed','reverse','close_only','latest','active','utility','flat','long_hold'])
def test_policy_core_if_available(mode):
    p=ROOT/'research/tradeflow/mark_6/execution_core_mark_6_4.py'
    if not p.exists():pytest.skip('Original core not in this checkout')
    spec=importlib.util.spec_from_file_location('reference_mark6',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.self_test()
    r=np.random.default_rng(23);n=100;ts=np.arange(n)*5.;et=ts+1;px=100+np.cumsum(r.normal(0,.1,n));last=np.array([px[-1]+.5]);sig=r.uniform(-1,1,n);mu=r.normal(0,15,n);starts=np.array([0,n]);h=20.;params=dict(threshold=.1,step=.25,band=.1,edge=2.,risk=.1,decay=1.)
    expected,*_=m.simulate((ts,et,px,last,sig,mu,starts,h),mode,scale=.5,cost=6.,**params);rr=Reference(Policy(mode,.5,h,params,6.))
    for t,e,p,s,u in zip(ts,et,px,sig,mu):rr.decision(Forecast(int(t*NS),p,max(-s,0.),1-abs(s),max(s,0.),u),int(e*NS),p)
    rr.close(last[0]);assert rr.equity/1e6-1==pytest.approx(expected['total_return'],abs=1e-10);assert rr.fees==pytest.approx(expected['fees']);assert rr.fills==expected['fills'];assert rr.episodes==expected['episodes']

@pytest.mark.parametrize('mode,targets',[
    ('timed',[1.,0.,1.]),('reverse',[1.,-1.,1.]),('close_only',[1.,0.,1.]),('latest',[1.,-1.,1.]),('active',[1.,-1.,1.]),('utility',[1.,-1.,1.]),('flat',[0.,0.,0.]),('long_hold',[1.,1.,1.])])
def test_modes_known_targets(mode,targets):
    p=Policy(mode,1.,5.,{'threshold':.1,'step':.25,'risk':.1},0.);rr=Reference(p);got=[]
    for i,sign in enumerate([1.,-1.,1.]):
        t=i*10*NS;got.append(rr.decision(Forecast(t,100.,max(-sign,0),0.,max(sign,0),sign*100.),t+NS,100.))
    assert got==targets

def test_outbox_ambiguous_never_resubmits(tmp_path):
    from live.mark6_bcs import Outbox,BCSBridge,BrokerSnapshot
    import time
    out=Outbox(tmp_path/'state.sqlite');uid=out.create('event-1','GAZP',10);out.set(uid,'UNKNOWN');out.close()
    out=Outbox(tmp_path/'state.sqlite');assert out.pending('GAZP')==[(uid,'event-1',10,'UNKNOWN')]
    class Mock:
        is_live=True
        def submit(self,o):raise AssertionError('No submission allowed')
    ns=time.time_ns();snap=BrokerSnapshot('GAZP',0,0,10000.,100.,99.,10,ns,True)
    with pytest.raises(RuntimeError,match='not approved'):BCSBridge(out,Mock()).submit_delta('event-2',snap,0,1,1000.,.0003,ns)
    with pytest.raises(RuntimeError,match='Reconciliation'):BCSBridge(out,Mock(),approved=True).submit_delta('event-2',snap,0,1,1000.,.0003,ns)
    out.close()

def test_cursor_overlap_nanosecond_and_page_cap(monkeypatch):
    import sys,types
    from src.agents.executor.market_data import Tape
    mod=types.ModuleType('src.data.providers.algopack_provider');mod.ENDPOINTS={'trades':'/trades/{ticker}'};mod._parse_moex_block=lambda res,name:res[name];monkeypatch.setitem(sys.modules,mod.__name__,mod)
    t=pd.Timestamp('2026-12-01 10:00:00.123456789',tz='Europe/Moscow')
    rows=pd.DataFrame(dict(ts=[t+pd.Timedelta(i,unit='ns') for i in [0,0,10,20,30]],TRADENO=np.arange(100,105),PRICE=100.,QUANTITY=1,BUYSELL='B'))
    class Response:
        def __init__(self,result):self.result=result
        def raise_for_status(self):pass
        def json(self):return self.result
    class Provider:
        mock=False;base_url='https://mock';timeout=1
        def __init__(self):self._session=self;self.n=3
        def get(self,url,params,timeout,verify):
            assert verify is True or (isinstance(verify,str) and Path(verify).is_file());start=params['start'];return Response({'trades.cursor':{'data':[[start,self.n,2]]},'trades':rows.iloc[start:min(start+2,self.n)].copy()})
        def _normalize_trades(self,raw,*args):return raw
    p=Provider();tape=Tape(p,'GAZP');a=tape.read('2026-12-01');assert a.tradeno.tolist()==[100,101,102];p.n=5;b=tape.read('2026-12-01');assert b.tradeno.tolist()==[103,104];assert tape.read('2026-12-01').empty

def test_local_export_load_if_present():
    from src.agents.executor.bundle import Bundle,discover
    paths=discover(ROOT/'models/mark_6')
    if not paths:pytest.skip('Local frozen model exports not in this checkout')
    for t,p in paths.items():
        import json
        from src.tradeflow import session_clock as clock
        if json.loads(p.read_text(encoding="utf8")).get("session_contract") != clock.contract():
            with pytest.raises(clock.MissingClose):
                Bundle(p)
            continue
        b=Bundle(p);a=sample(4000);f=window_features(*a,b.w,np.array([3999])).iloc[0]
        pp,mu,mat,k,db=b.predict(f,np.ones(len(CLUSTER_COLS),dtype='float32'))
        assert mat.shape==(1,len(b.names)) and np.isclose(pp.sum(),1) and np.isfinite(mu)

def test_ack_partial_and_status_unknown(tmp_path):
    from types import SimpleNamespace
    from live.mark6_bcs import Outbox,BCSBridge
    out=Outbox(tmp_path/'o.sqlite');i=out.create('e','GAZP',20);out.set(i,'ACKNOWLEDGED')
    class Mock:
        is_live=True
        def get_order_status(self,uid):
            assert uid==i
            return SimpleNamespace(ok=True,raw={'data':[{'transactionTime':'2026-12-01T10:00:00Z','orderStatus':'1','executedQuantity':10,'orderQuantity':20,'averagePrice':100}]})
    b=BCSBridge(out,Mock());assert b.query(i)['state']=='PARTIAL';assert out.pending('GAZP')[0][-1]=='PARTIAL';out.close()
