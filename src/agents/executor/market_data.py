"""MOEX trade tape: cursor paging or inclusive TRADENO paging with a tail watermark.
Never infer the end of a tape from a short page or consecutive trade IDs.
"""
from pathlib import Path
import os
import ssl
import sys
import tempfile
import atexit
import re
from functools import lru_cache
import certifi
import pandas as pd
import requests
from .features import normalize, merge, reference

# Local project-only trust; never change certifi or the Windows certificate store.
MOEX_CERT_DIR = Path(__file__).resolve().parents[3] / 'certificates' / 'moex'


def _ca_pem(path):
    """Accept a single CA certificate in either PEM or DER (.cer/.crt)."""
    raw=Path(path).read_bytes()
    if raw.lstrip().startswith(b'-----BEGIN CERTIFICATE-----'):
        pem=raw.strip().decode('ascii')
        if not re.fullmatch(r'-----BEGIN CERTIFICATE-----\s+[A-Za-z0-9+/=\s]+-----END CERTIFICATE-----',pem):
            raise ValueError('Expected exactly one PEM certificate')
        der=ssl.PEM_cert_to_DER_cert(pem)
    else:
        der=raw
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cadata=der)
    if ctx.cert_store_stats()['x509_ca']!=1 or ctx.cert_store_stats()['x509']!=1:
        raise ValueError('Expected exactly one CA certificate, not a server certificate')
    return ssl.DER_cert_to_PEM_cert(der).encode('ascii')


def _temp_ca_bundle(parts):
    with tempfile.NamedTemporaryFile(prefix='jerichon-moex-ca-',suffix='.pem',delete=False) as out:
        path=out.name
        try:
            for part in parts: out.write(part.rstrip()+b'\n')
        except BaseException:
            # File is closed by the context manager; cleanup also runs at exit.
            atexit.register(lambda: Path(path).unlink(missing_ok=True))
            raise
    def cleanup():
        try: Path(path).unlink(missing_ok=True)
        except OSError: pass
    atexit.register(cleanup)
    return path


@lru_cache(maxsize=4)
def _local_ca_bundle(root,sub):
    try:
        a,b=_ca_pem(root),_ca_pem(sub)
        if a==b: raise ValueError('Root and issuing certificates are identical')
        return _temp_ca_bundle([Path(certifi.where()).read_bytes(),a,b])
    except (OSError,ValueError) as exc:
        raise RuntimeError('Invalid local MOEX CA files; download the root and issuing CA from https://www.gosuslugi.ru/crt') from exc


def _local_ca_files():
    """Recognize official Windows download names and simple aliases."""
    def find(stem,alias):
        paths=[MOEX_CERT_DIR/(name+ext) for name in (stem,alias) for ext in ('.cer','.crt','.pem')]
        found=[p for p in paths if p.is_file()]
        if len(found)>1: raise RuntimeError(f'Multiple MOEX CA files for {alias}; keep only one in {MOEX_CERT_DIR}')
        return found[0] if found else None
    root=find('Russian Trusted Root CA','root');sub=find('Russian Trusted Sub CA','sub')
    if root is None and sub is None: return None
    if root is None or sub is None: raise RuntimeError(f'MOEX CA setup incomplete: place both root and issuing certificates in {MOEX_CERT_DIR}')
    return root,sub


@lru_cache(maxsize=1)
def _windows_ca_bundle():
    """Combine certifi with CA certificates trusted by Windows for TLS server auth."""
    roots=ssl.create_default_context(ssl.Purpose.SERVER_AUTH).get_ca_certs(binary_form=True)
    with tempfile.NamedTemporaryFile(prefix='jerichon-moex-ca-',suffix='.pem',delete=False) as out:
        path=out.name
        out.write(Path(certifi.where()).read_bytes()+b'\n')
        for der in roots:
            out.write(ssl.DER_cert_to_PEM_cert(der).encode('ascii'))
    def cleanup():
        try: Path(path).unlink(missing_ok=True)
        except OSError: pass
    atexit.register(cleanup)
    return path


def moex_verify():
    """Verify HTTPS using explicit MOEX CA, local NCA pair, or existing trust."""
    def explicit(key):
        value=os.environ.get(key,'').strip()
        if not value: return None
        path=Path(value).expanduser().resolve()
        if not path.is_file(): raise RuntimeError(f'{key}: trusted CA PEM file not found: {path}')
        return str(path)
    override=explicit('MOEX_CA_BUNDLE')
    if override: return override
    files=_local_ca_files()
    if files: return _local_ca_bundle(*files)
    for key in ('REQUESTS_CA_BUNDLE','CURL_CA_BUNDLE'):
        override=explicit(key)
        if override: return override
    return _windows_ca_bundle() if sys.platform=='win32' else True


def _get(session,url,**kwargs):
    try:
        return session.get(url,verify=moex_verify(),**kwargs)
    except requests.exceptions.SSLError as exc:
        raise RuntimeError('MOEX TLS verification failed. Download the official root and issuing CA from https://www.gosuslugi.ru/crt and place both in certificates/moex; restart the process. If already installed, check the selected CA bundle, proxy/VPN and system clock. HTTPS verification remains enabled.') from exc


def _trade_ids(raw):
    names=[c for c in raw.columns if str(c).lower() in ('tradeno','trade_id')]
    if not names: raise RuntimeError('No TRADENO in trade page')
    ids=pd.to_numeric(raw[names[0]],errors='raise')
    if ids.isna().any() or (pd.api.types.is_float_dtype(ids) and (ids.abs()>=2**53).any()):
        raise RuntimeError('Invalid/unsafe TRADENO')
    ints=ids.astype('int64')
    if not ids.eq(ints).all() or not ints.gt(0).all(): raise RuntimeError('Invalid TRADENO')
    return ints


def _trade_input(frame):
    """Project provider aliases to the five research fields, before case-folding.

    AlgoPackProvider retains PRICE/QUANTITY and adds price/quantity. Pandas
    turns those into duplicate labels when normalize() lowercases columns.
    Compare aliases by position (not by label), and reject conflicting values.
    No rescaling, dropping observations, or timestamp reinterpretation here.
    """
    if frame is None or frame.empty:
        return frame
    names = [str(c).lower() for c in frame.columns]
    aliases = {'ts': ('ts',), 'tradeno': ('tradeno', 'trade_id'),
               'price': ('price', 'tradeprice'), 'quantity': ('quantity',),
               'buysell': ('buysell', 'side')}
    result = {}
    for key, candidates in aliases.items():
        indices = [i for name in candidates for i, col in enumerate(names) if col == name]
        if not indices:
            raise ValueError(f'Trade input missing {key}; columns={list(frame.columns)}')
        # Prefer the research field (BUYSELL, not provider-derived side).
        # Numeric comparison preserves int64 IDs; never compare IDs as floats.
        first = frame.iloc[:, indices[0]]
        def comparable(col):
            if key in ('tradeno', 'price', 'quantity'):
                val = pd.to_numeric(col, errors='raise')
                if key == 'tradeno' and pd.api.types.is_float_dtype(val) and (val.abs() >= 2**53).any():
                    raise ValueError('Unsafe float TRADENO alias')
                return val
            if key == 'buysell':
                return col.astype(str).str.strip().str.upper().replace(
                    {'BUY':'B','SELL':'S','1':'B','1.0':'B','-1':'S','-1.0':'S'})
            return col
        if len(indices) > 1:
            expected = comparable(first)
            for i in indices[1:]:
                actual = comparable(frame.iloc[:, i])
                # Compare NA positions explicitly; no arbitrary first-column wins.
                equal = (expected.eq(actual) | (expected.isna() & actual.isna())).fillna(False)
                # The legacy provider maps only B/S and BUY/SELL to side.
                # For numeric BUYSELL it emits 'unknown'; this derived field
                # must not override the original research direction.
                if key == 'buysell' and names[indices[0]] == 'buysell' and names[i] == 'side':
                    equal |= actual.eq('UNKNOWN')
                if not equal.all():
                    raise ValueError(f'Conflicting trade aliases for {key}: {frame.columns[indices[0]]!r} and {frame.columns[i]!r}')
        result[key] = first
    return pd.DataFrame(result, index=frame.index)


def _canonical_page(provider, raw, ticker, day):
    """Use exchange trade time; for time-only values obtain the date from the response.
    Never assign a requested day to an undated trade (the live endpoint may return an old session).
    """
    if raw.empty: return normalize(None)
    raw=raw.copy(); cols={str(c).lower():c for c in raw.columns}
    for key,expected in (('secid',ticker),('boardid','TQBR')):
        if key in cols and not raw[cols[key]].astype(str).str.upper().eq(expected.upper()).all():
            raise RuntimeError(f'Unexpected {key} in trade page')
    tc=cols.get('tradetime')
    if tc is not None:
        text=raw[tc].astype(str).str.strip()
        time_only=text.str.fullmatch(r'\d{1,2}:\d{2}:\d{2}(?:\.\d{1,9})?')
        if time_only.any():
            dc=cols.get('tradedate') or cols.get('systime')
            if dc is None: raise RuntimeError('Time-only TRADETIME without exchange date')
            dates=raw[dc].astype(str).str.extract(r'^(\d{4}-\d{2}-\d{2})',expand=False)
            if dates[time_only].isna().any(): raise RuntimeError('Invalid exchange date')
            raw.loc[time_only,tc]=dates[time_only]+' '+text[time_only]
    ids=_trade_ids(raw).tolist()
    z=normalize(_trade_input(provider._normalize_trades(raw,ticker,day)))
    if len(z)!=len(raw) or z.tradeno.tolist()!=ids or not z.day.eq(day).all():
        raise RuntimeError('Invalid/duplicate/out-of-order/cross-day records in online tape')
    return z


def _trade_key(row):
    return (int(row.t),int(row.tradeno),float(row.price),float(row.quantity),int(row.s))


class TapeNotReady(RuntimeError):
    """Transient disagreement between the forward page and reverse watermark.

    The committed anchor is untouched. Retry later, never skip unseen trades.
    """


class Tape:
    def __init__(self,provider,ticker):
        self.provider=provider; self.ticker=ticker; self.day=None; self.offset=0; self.anchor=None; self.last=None; self.mode=None

    def _page(self,day,**params):
        from src.data.providers.algopack_provider import ENDPOINTS, _parse_moex_block
        p=self.provider
        url=p.base_url+ENDPOINTS['trades'].format(ticker=self.ticker)
        r=_get(p._session,url,params={'from':day,'till':day,**params},timeout=p.timeout)
        r.raise_for_status(); result=r.json()
        if not isinstance(result,dict) or 'trades' not in result:
            raise RuntimeError('Missing AlgoPack trades block')
        block=result['trades']
        if isinstance(block,dict) and (not isinstance(block.get('columns'),list) or not block['columns'] or not isinstance(block.get('data'),list)):
            raise RuntimeError('Invalid AlgoPack trades schema')
        return result,_parse_moex_block(result,'trades')

    def read(self,day):
        if self.provider.mock: raise RuntimeError('Mock AlgoPack is not a real market tape')
        if day!=self.day:
            self.day=day; self.offset=0; self.anchor=None; self.last=None; self.mode=None
        if self.mode=='tradeno': return self._read_tradeno(day)
        start=max(0,self.offset-1)
        result,raw=self._page(day,start=start,limit=5000)
        if 'trades.cursor' not in result and self.mode is None:
            # This route may not supply a cursor. Negotiate once, not on arbitrary failures.
            self.mode='tradeno'
            return self._read_tradeno(day)
        self.mode='cursor'
        return self._read_cursor(day,start,result,raw)

    def _read_cursor(self,day,start,result,raw):
        def cursor(result,raw,pos):
            c=result.get('trades.cursor',{}).get('data',[])
            if not c or len(c[0])<3: raise RuntimeError('Missing/invalid AlgoPack trade cursor after cursor mode selected')
            ix,total,psize=map(int,c[0][:3])
            if ix!=pos or total<0 or (len(raw)>0 and psize<=0): raise RuntimeError('Invalid cursor offset')
            return total
        goal=cursor(result,raw,start)
        if goal<self.offset: raise RuntimeError('Tape cursor moved backwards')
        frames=[]; pos=start
        while pos<goal:
            if raw.empty: raise RuntimeError('Unexpected empty trade page')
            n=min(len(raw),goal-pos); frames.append(raw.iloc[:n]); pos+=n
            if pos<goal:
                result,raw=self._page(day,start=pos,limit=5000)
                if cursor(result,raw,pos)<goal: raise RuntimeError('Tape shrank during pagination')
        if not frames:return normalize(None)
        z=_canonical_page(self.provider,pd.concat(frames,ignore_index=True),self.ticker,day)
        if self.anchor is not None:
            if _trade_key(z.iloc[0])!=self.anchor: raise RuntimeError('Cursor overlap mismatch')
            z=z.iloc[1:].reset_index(drop=True)
        if len(z)!=goal-self.offset: raise RuntimeError('Cursor row count mismatch')
        return self._commit(z)

    def _read_tradeno(self,day):
        # Fix a finite upper bound before fetching pages; new arrivals wait until next poll.
        _,tail=self._page(day,reversed=1,limit=1,previous_session=0)
        if tail.empty:
            if self.anchor is not None: raise RuntimeError('Trade tape disappeared after initialization')
            return normalize(None)
        if len(tail)!=1: raise RuntimeError('AlgoPack ignored reverse limit=1; cannot verify watermark')
        tip=_trade_key(_canonical_page(self.provider,tail,self.ticker,day).iloc[0])
        anchor=self.anchor
        if anchor is not None:
            if tip[1]<anchor[1] or tip[:2]<anchor[:2]: raise RuntimeError('Trade watermark moved backwards')
            if tip[1]==anchor[1]:
                if tip!=anchor: raise RuntimeError('Trade watermark overlap mismatch')
                return normalize(None)
        frames=[]
        # A forward response must include the anchor (next_trade=0). TRADENO gaps are normal.
        # First load starts at zero; never use reversed recent-tail as warmup.
        while True:
            _,raw=self._page(day,tradeno=0 if anchor is None else anchor[1],next_trade=0,reversed=0,limit=5000,previous_session=0)
            if raw.empty: raise TapeNotReady('Empty trade page before fixed watermark; retry from committed anchor')
            ids=_trade_ids(raw)
            if ids.duplicated().any() or not ids.is_monotonic_increasing:
                raise RuntimeError('TRADENO page is not strictly increasing')
            if anchor is not None and int(ids.iloc[0])!=anchor[1]:
                raise RuntimeError('TRADENO anchor missing; API ignored continuation or tape was truncated')
            # Require the exact watermark, never skip past it. Ignore later arrivals in this poll.
            if ids.iloc[-1]>=tip[1]:
                if not ids.eq(tip[1]).any(): raise RuntimeError('TRADENO watermark missing from trade page')
                raw=raw.loc[ids.le(tip[1])]
            z=_canonical_page(self.provider,raw,self.ticker,day)
            if anchor is not None:
                if _trade_key(z.iloc[0])!=anchor: raise RuntimeError('TRADENO overlap mismatch')
                z=z.iloc[1:].reset_index(drop=True)
            if z.empty:
                # The inclusive response verified the exact anchor but has no
                # successor, despite a newer reverse watermark. Try documented
                # exclusive continuation, not anchor+1 (IDs need not be consecutive).
                # A stale cache may still give no rows; retry the entire poll later.
                _,following=self._page(day,tradeno=anchor[1],next_trade=1,reversed=0,limit=5000,previous_session=0)
                if following.empty:
                    raise TapeNotReady('TRADENO pagination made no progress; forward snapshot behind watermark')
                fids=_trade_ids(following)
                if fids.duplicated().any() or not fids.is_monotonic_increasing:
                    raise RuntimeError('Exclusive TRADENO page is not strictly increasing')
                if int(fids.iloc[0])<=anchor[1]:
                    # No evidence of successful exclusive continuation. In
                    # particular never discard a repeated anchor and leap ahead.
                    raise TapeNotReady('TRADENO pagination made no progress; exclusive continuation repeated anchor')
                if fids.iloc[-1]>=tip[1]:
                    if not fids.eq(tip[1]).any():
                        raise RuntimeError('TRADENO watermark missing from exclusive trade page')
                    following=following.loc[fids.le(tip[1])]
                z=_canonical_page(self.provider,following,self.ticker,day)
            if anchor is not None and _trade_key(z.iloc[0])[:2]<=anchor[:2]:
                raise RuntimeError('Late/out-of-order trade: restart required')
            anchor=_trade_key(z.iloc[-1]); frames.append(z)
            if anchor[1]==tip[1]:
                if anchor!=tip: raise RuntimeError('TRADENO watermark mismatch')
                break
        return self._commit(pd.concat(frames,ignore_index=True))

    def _commit(self,z):
        # State changes only after the complete batch passed all checks.
        if len(z):
            if self.last is not None and _trade_key(z.iloc[0])[:2]<=self.last:
                raise RuntimeError('Late/out-of-order trade: restart required')
            self.anchor=_trade_key(z.iloc[-1]); self.last=self.anchor[:2]
            self.offset+=len(z)
        return z

def warm_history(root, ticker, today, provider=None):
    """Use newest available completed local sessions, grouped by actual MSK date."""
    base=Path(root)/'data/realtime'/ticker
    paths=sorted(base.glob('*/trades.parquet'),reverse=True)
    frames=[]
    # Include today's folder and neighbors because research canonicalizes actual dates.
    for path in paths[:20]:
        z=normalize(_trade_input(pd.read_parquet(path))); frames.append(z[z.day<today])
    if not frames: raise RuntimeError(f'{ticker}: no historical trades in {base}')
    z=merge(frames); history=[]; used=[]
    for day,g in z.groupby('day',sort=True):
        r=reference(g)
        if not r.empty: history.append(r); used.append(day)
    if len(history)<5: raise RuntimeError(f'{ticker}: need five completed usable sessions, found {len(history)}')
    return history[-5:],used[-5:]

def lot_size(ticker):
    """MOEX ISS security reference, TQBR; never assume one share per lot."""
    url=f'https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{ticker}.json'
    r=_get(requests,url,params={'iss.only':'securities','securities.columns':'SECID,BOARDID,LOTSIZE'},timeout=10); r.raise_for_status(); b=r.json()['securities']; df=pd.DataFrame(b['data'],columns=b['columns'])
    row=df[df.SECID.eq(ticker)&df.BOARDID.eq('TQBR')]
    if len(row)!=1: raise RuntimeError(f'{ticker}: cannot verify lot size')
    value=float(row.LOTSIZE.iloc[0]); n=int(value)
    if n<=0 or n!=value: raise RuntimeError('Invalid MOEX lot size')
    return n
