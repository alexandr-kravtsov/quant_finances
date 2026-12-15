import json
from types import SimpleNamespace
from threading import Event
import numpy as np
import pandas as pd
import pytest
from src.agents.executor import alor_tape as a
from src.agents.executor.features import NS, arrays, window_features, decision_indices, reference
from src.agents.executor.strategy import Strategy
from live import mark6_engine as e
from live.mark6_history import read_events

DAY='2026-12-09'
BASE=pd.Timestamp(DAY+' 12:00:00',tz='Europe/Moscow').value

def row(i,t,p=100.,qty=3,s=1):
    return dict(day=DAY,t=BASE+t,tradeno=2**53+i,price=p,quantity=qty,s=s,received_ns=BASE+t+20_000_000,received_wall_ns=BASE+t+3_346_000_000,existing=False,is_live=True,broker_timestamp=(BASE+t)//1_000_000)


def test_floor_seconds_id_order_and_precision():
    r=[row(2,100_000_000,102),row(1,900_000_000,101),row(3,NS+1,103)]
    z=a.model_rows(r)
    assert z.tradeno.tolist()==[2**53+1,2**53+2,2**53+3]
    assert z.t.tolist()==[BASE,BASE,BASE+NS]
    assert z.exchange_ns.tolist()==[BASE+900_000_000,BASE+100_000_000,BASE+NS+1]
    assert z.quantity.tolist()==[3,3,3]


def test_resequence_seal_and_late_error():
    b=a.SecondBuffer(DAY,grace_ns=200_000_000);r1=row(1,800_000_000);r2=row(2,100_000_000)
    b.add(r2);b.add(r1);b.add(r2)
    assert b.duplicates==1 and b.release(BASE+NS+100_000_000).empty
    z=b.release(BASE+NS+200_000_000)
    assert z.tradeno.tolist()==[r1['tradeno'],r2['tradeno']]
    b.add(r1) # duplicate replay of known ID is harmless
    assert b.duplicates==2
    with pytest.raises(a.AlorIntegrityError,match='Conflicting'):b.add(dict(r1,quantity=4))
    with pytest.raises(a.AlorIntegrityError,match='Late'):b.add(row(3,900_000_000))


def test_sealed_group_features_match_training_seconds():
    # Synthetic matched MOEX rows and ALOR rows with microseconds & out-of-order arrival.
    raw=[row(i,(i//3)*NS+(i%3)*120_000_000,p=100+(i%17)*.01,qty=1+i%7,s=1 if i%2 else -1) for i in range(1,500)]
    m=pd.DataFrame(raw);m['t']=m.t//NS*NS;m=m.sort_values(['t','tradeno'])
    z=a.model_rows(raw[::-1]);cols=['day','t','tradeno','price','quantity','s']
    pd.testing.assert_frame_equal(z[cols],m[cols].reset_index(drop=True))
    t,p,q,s=arrays(z);mt,mp,mq,ms=arrays(m)
    pd.testing.assert_frame_equal(window_features(t,p,q,s,25,decision_indices(t)),window_features(mt,mp,mq,ms,25,decision_indices(mt)))


def test_clock_two_hosts_and_no_hardcoded_offset(monkeypatch):
    monkeypatch.setattr(a,'ntp_query',lambda h:{'local_minus_ntp_ms':3326. if 'windows' in h else 3328.,'rtt_ms':30.})
    c=a.PaperClock()
    assert c.offset_ms==3327.
    assert abs((a.time.time_ns()-c.now())/1e6-3327.)<20.
    monkeypatch.setattr(a,'ntp_query',lambda h:{'local_minus_ntp_ms':0. if 'windows' in h else 3326.,'rtt_ms':30.})
    def unavailable(*args):raise a.AlorIntegrityError('mock HTTPS unavailable')
    monkeypatch.setattr(a,'alor_clock_interval',unavailable)
    with pytest.raises(a.AlorIntegrityError,match='inconsistent'):a.PaperClock()


def fake_bundle():
    class B:
        w=25;h=140.;meta=dict(run_id='mock',policy='reverse',research_roundtrip_bps=6.,max_entry_wait_seconds=5.,signal_scale=1.,horizon_seconds=140.,policy_params={'threshold':.1})
        def predict(self,f,regime):return np.array([.1,.2,.7]),10.,np.array([[float(f.tfi)]]),0,-1
    return B()


def test_sealed_strategy_equivalent_to_grouped_replay():
    rows=[row(i,(i//4)*NS+(i%4)*120_000_000,p=100+(i%17)*.01,qty=1+i%5,s=1 if i%2 else -1) for i in range(1,500)]
    z=a.model_rows(rows);refs=[reference(z)]*5
    normal=Strategy(fake_bundle(),refs,10000.,capture=True);sealed=Strategy(fake_bundle(),refs,10000.,capture=True)
    ev=normal.push(z,True,-1)
    # Standard Strategy.push retains its final group; compare exact same completed input.
    end=z.t.iloc[-1];done=z[z.t<end]
    ev2=[]
    for _,g in done.groupby('t',sort=True):ev2.extend(sealed.push_complete(g,True,-1))
    assert len(ev)==len(ev2)>0
    assert [(f.ts,et,p,target) for f,et,p,target in ev]==[(f.ts,et,p,target) for f,et,p,target in ev2]
    assert sealed.reference.fills==normal.reference.fills
    with pytest.raises(RuntimeError,match='chronology'):sealed.push_complete(done.tail(1),True,-1)


def test_alor_worker_strict_and_paper_fill(tmp_path,monkeypatch):
    base=BASE;clock=[BASE];
    class Clock:
        def __init__(self,*args):pass
        offset_ms=3326.
        def now(self):return clock[0]
    monkeypatch.setattr(a,'PaperClock',Clock)
    monkeypatch.setattr(e,'Bundle',lambda p:fake_bundle())
    hist=a.model_rows([row(i,(i//4-100)*NS+(i%4)*120_000_000,100+(i%17)*.01,1+i%5,1 if i%2 else -1) for i in range(1,300)])
    refs=[reference(hist)]*5
    monkeypatch.setattr(a,'completed_history',lambda *args,**kwargs:(refs,['2026-12-01']*5))
    warm=a.model_rows([row(i,(i//4-100)*NS+(i%4)*120_000_000,100+(i%17)*.01,1+i%5,1 if i%2 else -1) for i in range(300,600)])
    delta=a.model_rows([row(i,(i//4)*NS+(i%4)*120_000_000,100+(i%17)*.01,1+i%5,1 if i%2 else -1) for i in range(600,680)])
    # Align simulated clock with each delivered batch; only post-cutover model decisions allowed.
    class Tape:
        def __init__(self,*args):self.alor=None;self.last=None;self.anchor=None;self.last_exchange_ns=None;self.n=0;self.closed=False;self.stop=args[-1]
        def lot_size(self):return 10
        def read(self,day):
            self.n+=1
            if self.n<=2:z=warm if self.n==1 else delta.iloc[:0]
            else:
                k=self.n-3;z=delta[delta.t==delta.t.unique()[k]] if k<len(delta.t.unique()) else delta.iloc[:0]
                if z.empty:self.stop.set();return z
                clock[0]=int(z.t.iloc[-1])+NS+300_000_000
            if len(z):self.last=(int(z.t.iloc[-1]),int(z.tradeno.iloc[-1]));self.anchor=self.last;self.last_exchange_ns=int(z.exchange_ns.iloc[-1])
            return z
        def warm_ready(self):return self.n>=2
        def healthy(self):return True
        def telemetry(self):return {'data_source':'ALOR_WS','wire_age_ms':20.,'clock_offset_ms':3326.}
        def close(self):self.closed=True
    monkeypatch.setattr(a,'AlorTape',Tape)
    with pytest.raises(ValueError):e.Worker(tmp_path,'GAZP','dummy',10000.,source='alor',paper_max_age=30.)
    w=e.Worker(tmp_path,'GAZP','dummy',10000.,source='alor',poll=.001);w.run();v=w.snapshot()
    assert v['state']=='STOPPED' and v['data_source']=='ALOR_WS' and v['session_fills']>=1
    events=list(read_events(w.logpath));assert len([x for x in events if x['kind']=='alor_warmup_complete'])==1
    batches=[x for x in events if x['kind']=='raw_batch']; assert batches and all(x['complete_groups'] for x in batches)
    assert batches[0]['armed'] is False and batches[0]['precise_rows'][0][0]>2**53
    assert all(x['signal_age_seconds']<=5 for x in events if x['kind']=='paper_fill')


def test_alor_lots_and_snapshot_subscription(monkeypatch,tmp_path):
    class Resp:
        status_code=200
        def json(self):return {'symbol':'GAZP','exchange':'MOEX','board':'TQBR','lotsize':10}
    class Session:
        def get(self,*a,**kw):return Resp()
        def close(self):pass
    class Alor:
        def __init__(self,*a):self.session=Session()
        def access(self):return 'fake'
    monkeypatch.setattr(a,'Alor',Alor);monkeypatch.setattr(a,'read_cfg',lambda x:{'ALOR_REFRESH_TOKEN':'fake'})
    tape=a.AlorTape(tmp_path,'GAZP',DAY,SimpleNamespace(now=lambda:BASE,offset_ms=0),25,Event())
    assert tape.lot_size()==10
    tape.close()


def test_ws_protocol_preserves_raw_time_and_no_orders(monkeypatch,tmp_path):
    import asyncio, websockets
    class S:
        def close(self):pass
    class Alor:
        def __init__(self,*args):self.session=S()
        def access(self):return 'fake'
    monkeypatch.setattr(a,'Alor',Alor);monkeypatch.setattr(a,'read_cfg',lambda x:{'ALOR_REFRESH_TOKEN':'fake'})
    now=[BASE]; stop=Event(); requests=[]
    class WS:
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def send(self,s):requests.append(json.loads(s));self.guid=requests[0]['guid'];self.n=0
        async def recv(self):
            self.n+=1
            if self.n==1:return json.dumps({'requestGuid':self.guid,'httpCode':200})
            if self.n==2: event=BASE-2*NS+125_000_000; existing=False
            else: event=BASE+NS+500_000_000; existing=False;now[0]=event+20_000_000;stop.set()
            return json.dumps({'guid':self.guid,'data':{'id':2**53+self.n,'symbol':'GAZP','board':'TQBR','qty':5,'price':100.2,'side':'buy','time':pd.Timestamp(event,unit='ns',tz='UTC').isoformat(),'timestamp':event//1_000_000,'existing':existing}})
    monkeypatch.setattr(websockets,'connect',lambda *args,**kwargs:WS())
    tape=a.AlorTape(tmp_path,'GAZP',DAY,SimpleNamespace(now=lambda:now[0],offset_ms=0),25,stop)
    asyncio.run(tape._ws())
    assert tape.ack and tape.ws_live==1 and tape.snapshot_rows==1
    assert len(requests)==1 and requests[0]['opcode']=='AllTradesGetAndSubscribe' and requests[0]['depth']==a.DEPTH
    assert tape.queue[0]['existing'] is False and tape.queue[0]['is_live'] is False
    assert tape.queue[1]['tradeno']==2**53+3 and tape.last_wire_age_ms==20.
    tape.close()


def test_five_completed_history_dates_and_floor(monkeypatch,tmp_path):
    seen=[]
    def history(alor,ticker,day):
        seen.append(day)
        if day=='2026-12-06':return a.frame([]),{'total':0,'pages_complete':True}
        base=pd.Timestamp(day+' 12:00:00',tz='Europe/Moscow').value
        z=pd.DataFrame([dict(day=day,t=base+i*NS+123_456_789,tradeno=100+i,price=100+i*.01,quantity=10,s=1 if i%2 else -1) for i in range(100)])
        return z,{'total':len(z),'pages_complete':True,'outside_msk_day':0}
    monkeypatch.setattr(a,'history',history)
    monkeypatch.setattr(a,'parquet',lambda *args:None)
    hist,dates=a.completed_history(tmp_path,'GAZP',DAY,object(),Event())
    assert len(hist)==5 and dates==['2026-12-03','2026-12-04','2026-12-05','2026-12-07','2026-12-08']
    assert seen==list(reversed(['2026-12-03','2026-12-04','2026-12-05','2026-12-06','2026-12-07','2026-12-08']))
    assert all(not h.empty for h in hist)
