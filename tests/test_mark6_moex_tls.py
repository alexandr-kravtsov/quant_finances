import ssl
import re
import certifi
from pathlib import Path
import pytest
import requests
from src.agents.executor import market_data as md

@pytest.fixture(autouse=True)
def clean_env(monkeypatch,tmp_path):
    monkeypatch.setattr(md,'MOEX_CERT_DIR',tmp_path/'moex')
    for key in ('MOEX_CA_BUNDLE','REQUESTS_CA_BUNDLE','CURL_CA_BUNDLE'):
        monkeypatch.delenv(key,raising=False)


def test_explicit_ca(monkeypatch,tmp_path):
    pem=tmp_path/'ca.pem';pem.write_text('test fixture')
    monkeypatch.setenv('MOEX_CA_BUNDLE',str(pem))
    assert md.moex_verify()==str(pem)
    pem.unlink()
    with pytest.raises(RuntimeError,match='not found'):md.moex_verify()


def test_platform_default(monkeypatch):
    monkeypatch.setattr(md.sys,'platform','linux');assert md.moex_verify() is True
    monkeypatch.setattr(md.sys,'platform','win32')
    monkeypatch.setattr(md,'_windows_ca_bundle',lambda:'trusted.pem')
    assert md.moex_verify()=='trusted.pem'


def test_lot_uses_ca(monkeypatch,tmp_path):
    pem=tmp_path/'ca.pem';pem.touch();monkeypatch.setenv('MOEX_CA_BUNDLE',str(pem))
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'securities':{'columns':['SECID','BOARDID','LOTSIZE'],'data':[['GAZP','TQBR',10]]}}
    def get(url,**kwargs):
        assert kwargs['verify']==str(pem);return Response()
    monkeypatch.setattr(md.requests,'get',get)
    assert md.lot_size('GAZP')==10


def test_tls_failure_no_insecure_retry(monkeypatch):
    monkeypatch.setattr(md,'moex_verify',lambda:True)
    calls=[]
    class Session:
        def get(self,url,**kwargs):
            calls.append(kwargs['verify']);raise requests.exceptions.SSLError('bad cert')
    with pytest.raises(RuntimeError,match='verification remains enabled'):md._get(Session(),'https://iss.moex.com')
    assert calls==[True]


@pytest.fixture
def local_pair(tmp_path):
    # Test-only roots from certifi, not distributed as MOEX certificates.
    pem=Path(certifi.where()).read_bytes()
    certs=re.findall(rb'-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----',pem,re.S)
    assert len(certs)>1
    md.MOEX_CERT_DIR.mkdir()
    root=md.MOEX_CERT_DIR/'Russian Trusted Root CA.cer'
    sub=md.MOEX_CERT_DIR/'Russian Trusted Sub CA.crt'
    root.write_bytes(ssl.PEM_cert_to_DER_cert(certs[0].decode('ascii')))
    sub.write_bytes(certs[1])
    return root,sub


def test_local_pair_der_and_pem(local_pair,monkeypatch):
    monkeypatch.setenv('REQUESTS_CA_BUNDLE','nonexistent-global.pem')
    path=md.moex_verify()
    assert Path(path).is_file()
    for cert in local_pair:
        assert md._ca_pem(cert).strip() in Path(path).read_bytes()
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);ctx.load_verify_locations(cafile=path)
    assert ctx.cert_store_stats()['x509_ca']>1
    assert md.moex_verify()==path


def test_local_pair_missing(local_pair):
    local_pair[1].unlink()
    with pytest.raises(RuntimeError,match='setup incomplete'):md.moex_verify()


def test_local_pair_invalid(local_pair):
    local_pair[1].write_text('not a certificate')
    with pytest.raises(RuntimeError,match='Invalid local MOEX CA'):md.moex_verify()


def test_explicit_moex_override_precedes_local(local_pair,monkeypatch,tmp_path):
    path=tmp_path/'override.pem';path.touch()
    monkeypatch.setenv('MOEX_CA_BUNDLE',str(path))
    assert md.moex_verify()==str(path)


def test_local_pair_used_for_both_moex_hosts(local_pair):
    class Session:
        def get(self,url,**kwargs):
            assert kwargs['verify']==md.moex_verify()
            assert Path(kwargs['verify']).is_file()
            return url
    for host in ('iss.moex.com','apim.moex.com'):
        url=f'https://{host}/iss/test.json'
        assert md._get(Session(),url)==url
