import asyncio, json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from live import mark6_alor_probe as p

DAY='2026-12-08'
BASE=9007199254740993

def row(i=0, **kw):
    return dict(id=BASE+i,symbol='GAZP',board='TQBR',qty=2,price=100.25,time='2026-12-08T10:00:00.1234567Z',side='buy',existing=False,**kw)

def data(n=3): return p.frame([p.alor_row(row(i),'GAZP') for i in range(n)])

def test_exact_id_and_timestamp():
    x=p.alor_row(row(),'GAZP'); assert x['tradeno']==BASE and x['t']%10**9==123456700 and x['day']==DAY and x['s']==1
    with pytest.raises(ValueError): p.alor_row(dict(row(),id=float(BASE)),'GAZP')
    with pytest.raises(ValueError): p.alor_row(dict(row(),time='2026-12-08T10:00:00'),'GAZP')


def test_id_and_composition_are_distinct():
    m=data(); a=m.copy(); a.tradeno+=100; a.quantity*=10
    r,_=p.compare(a,m,10); assert r['common_ids']==0
    hit=[x for x in r['composition_hypotheses'] if x['bucket_ns']==1 and x['alor_qty_factor']==.1 and x['side_multiplier']==1][0]
    assert hit['matched']==3 and hit['moex_coverage_pct']==100
    r,_=p.compare(a.iloc[:2],m,10); hit=[x for x in r['composition_hypotheses'] if x['bucket_ns']==1 and x['alor_qty_factor']==.1 and x['side_multiplier']==1][0]; assert hit['matched']==2


def test_matched_time_and_duplicates():
    m=data(); a=m.copy(); a.t+=1000000; a=pd.concat([a,a.iloc[:1]],ignore_index=True)
    r,_=p.compare(a,m); assert r['common_ids']==3 and r['alor']['duplicates']==1 and r['matched_ids']['time_within_1ms_pct']==100 and r['all_five_exact_pct_of_moex']==0
    a.loc[3,'price']=99; r,_=p.compare(a,m); assert r['alor']['conflicting_ids']==1


def test_empty_reports():
    r,_=p.compare(p.empty(),data()); assert r['common_ids']==0 and r['alor_id_coverage_pct'] is None
    assert p.stats([])=={'n':0}


def test_history_pagination(monkeypatch):
    monkeypatch.setattr(p.time,'sleep',lambda _:None)
    class Api:
        def page(self,t,params):
            assert params['format']=='Simple' and params['instrumentGroup']=='TQBR'; i=params['offset']; return {'total':3,'list':[row(j) for j in range(i,min(i+2,3))]}
    z,meta=p.history(Api(),'GAZP',DAY,2); assert len(z)==3 and meta['pages_complete'] and z.tradeno.iloc[0]==BASE
    class Repeated:
        def page(self,t,params): return {'total':2,'list':[row()]}
    with pytest.raises(RuntimeError,match='Repeated'): p.history(Repeated(),'GAZP',DAY,1)


def test_live_matching_and_snapshot(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'parquet',lambda *args:None)
    m=data(); a=m.copy(); a['existing']=False; a['received_ns']=a.t+100000000; m['received_ns']=m.t+6000000000
    snapshot=a.iloc[:1].copy(); snapshot['existing']=True; a=pd.concat([snapshot,a])
    result=p.live_report(dict(ws_rows=a.to_dict('records'),rest_rows=m.to_dict('records'),rest_polls=[250.],rest_ready_ns=int(m.t.min()-1),ack_ns=int(m.t.min()-1),ws_ack=True,ws_end_ns=int(m.t.max()+1),ws_errors=[],rest_errors=[],ws_invalid=0),DAY,1,tmp_path,'GAZP')
    assert result['ws_live_rows']==3 and result['comparison']['common_ids']==3 and result['rest_minus_ws_receive_ms']['p50']==5900
    p.write_json(tmp_path/'result.json',result); assert json.loads((tmp_path/'result.json').read_text())['ws_live_rows']==3


def test_read_cfg_literal(tmp_path,monkeypatch):
    (tmp_path/'API.env').write_text("ALOR_REFRESH_TOKEN='abc${NOT_DEFINED}'\n",encoding='utf-8'); assert p.read_cfg(tmp_path)['ALOR_REFRESH_TOKEN']=='abc${NOT_DEFINED}'


def test_ws_protocol(monkeypatch):
    import websockets
    class Fake:
        async def __aenter__(self): return self
        async def __aexit__(self,*args): return None
        async def ping(self):
            f=asyncio.get_running_loop().create_future(); f.set_result(None); return f
        async def send(self,s):
            req=json.loads(s); assert req['opcode']=='AllTradesGetAndSubscribe' and req['token']=='fake' and req['includeVirtualTrades'] is False
            self.messages=[json.dumps({'httpCode':200,'requestGuid':req['guid']})]+[json.dumps({'data':row(i),'guid':req['guid']}) for i in range(20)]
        async def recv(self): return self.messages.pop(0)
    monkeypatch.setattr(websockets,'connect',lambda *a,**kw:Fake())
    results={'GAZP':{}}; asyncio.run(p.ws_capture('fake',['GAZP'],1,results,True)); r=results['GAZP']; assert r['ws_ack'] and len(r['ws_rows'])==20 and not r['ws_errors']


def test_raw_features_equal():
    a=data(60); a.t+=np.arange(len(a))*p.NS; a.price+=np.arange(len(a))*.01
    r=p.features_compare(a,a,25); assert r['common_decision_buckets']>0 and r['features']['tfi']['equal_pct']==100


def test_auth_post(monkeypatch):
    a=p.Alor('fake-refresh')
    class Response:
        status_code=200
        def json(self): return {'AccessToken':'fake-access'}
    def post(url,**kw):
        assert url==p.AUTH and kw['json']=={'token':'fake-refresh'} and kw['allow_redirects'] is False
        return Response()
    monkeypatch.setattr(a.session,'post',post); assert a.access()=='fake-access'; assert a.access()=='fake-access'
