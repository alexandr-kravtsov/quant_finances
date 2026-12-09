import json
from types import SimpleNamespace
import struct
import pandas as pd
import pytest
from live import mark6_alor_verify as v
from live import mark6_alor_probe as p


def sample(day='2026-12-08',ticker='GAZP'):
    t=pd.Timestamp(day+' 10:00:00',tz=p.MSK).value
    return pd.DataFrame({'day':[day]*3,'t':[t,t+1000000,t+2000000],'tradeno':[2**53+1,2**53+2,2**53+3],'price':[100.,100.,101.],'quantity':[1,1,2],'s':[1,1,-1]})


def test_index_and_cache(tmp_path):
    day='2026-12-08'; root=tmp_path/'data'
    for t in ['GAZP','ROSN']:
        f=root/'realtime'/t/day/'trades.parquet'; f.parent.mkdir(parents=True); f.touch()
    bad=root/'diagnostics'/'GAZP'/day/'trades.parquet'; bad.parent.mkdir(parents=True); bad.touch()
    assert len(v.local_index(root,['GAZP','ROSN'])['GAZP'][day])==1
    cache=root/'diagnostics/alor_probe/20261209_193329_125787'/f'{day}_GAZP_alor.parquet'; cache.parent.mkdir(parents=True); cache.touch()
    assert v.cached_file(tmp_path,[],'GAZP',day)==cache


def test_local_canonical_and_cache(monkeypatch,tmp_path):
    z=sample(); day=z.day[0]; a=z.rename(columns={'tradeno':'TRADENO','price':'TRADEPRICE','quantity':'QUANTITY'}); a['ts']=pd.to_datetime(a.t,unit='ns',utc=True); a['BUYSELL']=a.s.map({1:'B',-1:'S'}); a['SECID']='GAZP'; a['BOARDID']='TQBR'
    monkeypatch.setattr(pd,'read_parquet',lambda path:a.copy())
    m,detail=v.read_local([tmp_path/'trades.parquet'],day,'GAZP'); b=v.read_cache(tmp_path/'cache.parquet','GAZP',day)
    assert m.tradeno.tolist()==z.tradeno.tolist()==b.tradeno.tolist()
    assert detail[0]['removed_rows']==0
    assert p.compare(b,m,10)[0]['all_five_exact_pct_of_moex']==100
    a['TRADENO']=a.TRADENO.astype(float)
    with pytest.raises(ValueError): v.read_cache(tmp_path/'cache.parquet','GAZP',day)


def test_history_cached_no_network(monkeypatch,tmp_path):
    day='2026-12-08'; z=sample(day); root=tmp_path/'data'; f=root/'realtime/GAZP'/day/'trades.parquet'; f.parent.mkdir(parents=True); f.touch(); c=root/'20261209_193329_125787'/f'{day}_GAZP_alor.parquet'; c.parent.mkdir(); c.touch()
    monkeypatch.setattr(v,'read_local',lambda *a:(z,[])); monkeypatch.setattr(v,'read_cache',lambda *a:z.copy()); monkeypatch.setattr(p,'Alor',lambda *a:pytest.fail('Should not access ALOR or MOEX network'))
    folder=tmp_path/'out'; folder.mkdir(); args=SimpleNamespace(root=tmp_path,moex_root=None,tickers=['GAZP'],dates=[day],days=3,alor_cache=[],lot_sizes={'GAZP':10})
    r=v.history_run(args,folder); assert r['status']=='COMPARED_NOT_CERTIFIED'; assert r['days'][day]['GAZP']['common_time_comparison']['common_ids']==3; assert (folder/'history_summary.json').is_file()


def test_ntp_offset():
    t0=1796834000000000000; t3=t0+40_000_000; req=bytearray(48); req[40:48]=v.ntp_stamp(t0); response=bytearray(48); response[0]=0x24; response[1]=2; response[24:32]=req[40:48]; response[32:40]=v.ntp_stamp(t0-3_000_000_000+20_000_000); response[40:48]=response[32:40]
    r=v.ntp_metrics(response,req,t0,t3); assert r['local_minus_ntp_ms']==pytest.approx(3000,abs=.001); assert r['rtt_ms']==40
    response[24]=0
    with pytest.raises(ValueError): v.ntp_metrics(response,req,t0,t3)


def test_consensus_and_latency():
    def c(x,y): return {'ntp':{'a':{'best':{'local_minus_ntp_ms':x,'rtt_ms':10}},'b':{'best':{'local_minus_ntp_ms':y,'rtt_ms':20}}}}
    assert v.consensus(c(3000,3010),c(3000,3010))==3005
    assert v.consensus(c(3000,3010),c(0,0)) is None
    z=sample(); z['received_ns']=z.t+3_025_000_000; z['broker_timestamp']=z.t//10**6; z['existing']=[False,False,True]
    r=v.latency_stats(z,3000); assert r['rows']==2; assert r['ntp_corrected_age_time_ms']['p50']==25; assert r['timestamp_minus_time_ms']['p50']==0
    assert 'ntp_corrected_age_time_ms' not in v.latency_stats(z)


def test_clock_http_bounds(monkeypatch):
    monkeypatch.setattr(v.time,'sleep',lambda _:None)
    monkeypatch.setattr(v,'ntp_query',lambda _: {'local_minus_ntp_ms':3000,'rtt_ms':10})
    class Response:
        status_code=200
        def json(self): return int(v.time.time())-3
    alor=SimpleNamespace(access=lambda:'fake',session=SimpleNamespace(get=lambda *a,**k:Response()))
    r=v.clock_sample(alor,['a','b']); lo,hi=r['alor_server_offset_interval_ms']; assert lo<=3000<=hi; assert len(r['alor_server'])==5


def test_saved_clock_no_retroactive_correction(monkeypatch,tmp_path):
    z=sample(); z['received_ns']=z.t+3_025_000_000; z['broker_timestamp']=z.t//10**6; z['existing']=False
    z=z.rename(columns={'tradeno':'TRADENO','price':'TRADEPRICE','quantity':'QUANTITY'})
    monkeypatch.setattr(pd,'read_parquet',lambda path:z.copy())
    args=SimpleNamespace(saved_ws=tmp_path,root=tmp_path,moex_root=None,tickers=['GAZP'],lot_sizes={'GAZP':10})
    r=v.saved_run(args,tmp_path); item=r['tickers']['GAZP']; assert item['status']=='ANALYZED'; assert item['age_timestamp_ms']['p50']==3025; assert 'ntp_corrected_age_time_ms' not in item
