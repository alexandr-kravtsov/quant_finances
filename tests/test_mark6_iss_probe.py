from live.mark6_iss_probe import frames,frame,stats,canonical,compare,redact

def test_frames():
    assert list(frames(frame('CONNECTED',{'version':'1.2'})))[0][:2]==('CONNECTED',{'version':'1.2'})
    assert len(list(frames('\nMESSAGE\nsubscription:x\n\n{}\0\nRECEIPT\n\n\0')))==2

def test_trade_contract():
    row=dict(TRADENO=20018802310101010,TRADETIME='12:01:02',TRADEDATE='2026-12-08',PRICE=100,QUANTITY=10,BUYSELL='B')
    assert canonical(row,0)[0]==row['TRADENO']
    assert canonical(dict(row,TRADENO=float(row['TRADENO'])),0) is None
    assert canonical(dict(row,TRADEDATE=None),0) is None
    assert canonical(dict(LAST=100,QTY=1,TIME='12:01:02'),0) is None

def test_compare():
    r=[(1,10,100.,2.,1,2000000),(2,20,101.,2.,-1,3000000),(3,30,102.,1.,1,4000000)]
    w=[(1,10,100.,2.,1,1000000),(3,30,103.,1.,1,2000000)]
    c=compare(r,w); assert c['rest_only']==1 and c['field_mismatches']==1 and c['matched_ids']==2
    assert c['rest_minus_ws_receive_ms']['p50']==1.5
    assert compare(r,[])['status']=='INSUFFICIENT_TRADE_DATA'

def test_stats_and_redact():
    assert stats([])=={'n':0};assert stats([0,10])['p95']==9.5
    assert redact({'token':'secret','message':'bad secret'},['secret'])=={'message':'bad [REDACTED]'}


def test_exact_credentials(tmp_path,monkeypatch):
    from live.mark6_iss_probe import read_credentials
    p=tmp_path/'API.env'
    p.write_text('MOEX_WS_LOGIN="test@example.org"\nMOEX_WS_PASSCODE=\'a${OTHER}:#z\'\n',encoding='utf-8-sig')
    monkeypatch.setenv('OTHER','bad'); monkeypatch.setenv('MOEX_WS_PASSCODE','old')
    assert read_credentials(p)['passcode']=='a${OTHER}:#z'
    assert read_credentials(p)['login']=='test@example.org'


def test_auth_error_and_success(tmp_path):
    import asyncio
    from live.mark6_iss_probe import auth_probe,Log
    credentials=dict(domain='passport',login='test@example.org',passcode='private:secret')
    class Socket:
        def __init__(self,response): self.response=response; self.sent=[]
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def send(self,data): self.sent.append(data)
        async def recv(self): return self.response
    log=Log(tmp_path/'events.jsonl',[credentials['login'],credentials['passcode']])
    bad=Socket(b'ERROR\nmessage:gateway.access-denied\n\nprivate:secret test@example.org\0')
    r=asyncio.run(auth_probe(credentials,None,log,lambda *a,**k:bad))
    assert r['status']=='AUTH_ERROR' and r['server']['message']=='gateway.access-denied'
    assert len(bad.sent)==1 and bad.sent[0]==frame('CONNECT',credentials)
    assert 'private:secret' not in str(r) and 'test@example.org' not in log.path.read_text()
    good=Socket(b'CONNECTED\n\n{"resources":["MXSE.securities"]}\0')
    r=asyncio.run(auth_probe(credentials,None,log,lambda *a,**k:good))
    assert r['status']=='CONNECTED' and r['metadata']['resources']==['MXSE.securities']


def test_auth_handshake_failure(tmp_path):
    import asyncio
    from live.mark6_iss_probe import auth_probe,Log
    def fail(*a,**k): raise OSError('network unavailable')
    r=asyncio.run(auth_probe(dict(domain='DEMO',login='guest',passcode='guest'),None,Log(tmp_path/'log',[]),fail))
    assert r['status']=='ERROR' and r['stage']=='HANDSHAKE'
