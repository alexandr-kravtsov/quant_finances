"""Read-only local MOEX vs ALOR history, and independent ALOR clock diagnostics.
Uses the previously installed mark6_alor_probe helpers; never calls AlgoPack.
"""
from __future__ import annotations
import argparse, asyncio, json, os, re, socket, struct, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from live import mark6_alor_probe as p

NS = 10**9
NTP_EPOCH = 2208988800
DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def local_index(base, tickers):
    """Only raw trade files in a ticker/date directory; never feature datasets."""
    found = {t: {} for t in tickers}
    for path in sorted(base.rglob('trades.parquet')):
        parts = path.relative_to(base).parts[:-1]
        if any(x.lower() in ('diagnostics', 'live_state', 'alor_probe') for x in parts):
            continue
        dates = [x for x in parts if DATE.fullmatch(x)]
        ts = [t for t in tickers if t in (x.upper() for x in parts)]
        if len(ts) == 1 and len(dates) == 1:
            found[ts[0]].setdefault(dates[0], []).append(path)
    return found


def read_local(paths, day, ticker):
    from src.agents.executor.market_data import _trade_input
    from src.agents.executor.features import normalize
    frames = []; detail = []
    for path in paths:
        raw = pd.read_parquet(path)
        cols = {str(c).lower(): c for c in raw.columns}
        # Validate board/ticker when present; don't mix a different market.
        for k, expected in [('secid',ticker),('ticker',ticker),('boardid','TQBR')]:
            if k in cols and not raw[cols[k]].astype(str).str.upper().eq(expected).all():
                raise ValueError(f'{path.name}: mixed/unexpected {k}')
        if 'ts' not in cols:
            key=cols.get('tradetime')
            if key is None: raise ValueError('Local trades missing ts/TRADETIME')
            value=raw[key].astype(str).str.strip()
            only=value.str.fullmatch(r'\d{1,2}:\d{2}:\d{2}(?:\.\d{1,9})?')
            date=cols.get('tradedate') or cols.get('systime')
            if only.any():
                if date is None: raise ValueError('Time-only TRADETIME without explicit exchange date')
                d=raw[date].astype(str).str.extract(r'^(\d{4}-\d{2}-\d{2})',expand=False)
                if d[only].isna().any(): raise ValueError('Invalid exchange date')
                value.loc[only]=d.loc[only]+' '+value.loc[only]
            raw=raw.assign(ts=pd.to_datetime(value,format='mixed',errors='raise'))
        z=normalize(_trade_input(raw)); selected=z[z.day.eq(day)]
        detail.append(dict(file=str(path),raw_rows=len(raw),normalized_rows=len(z),outside_day_rows=len(z)-len(selected),removed_rows=len(raw)-len(z)))
        frames.append(selected)
    if not frames: return p.empty(),detail
    z,quality=p.canonical(pd.concat(frames,ignore_index=True))
    if quality['conflicting_ids']: raise ValueError('Conflicting IDs across local files')
    return z,detail


def cached_file(root, cache, ticker, day):
    name=f'{day}_{ticker}_alor.parquet'
    for base in cache:
        matches=[base/name] if base.is_dir() else []
        for x in matches:
            if x.is_file(): return x
    # Only the probe's output folders, not arbitrary input sources.
    candidates=[]
    for base in (root/'data/diagnostics/alor_probe',root/'data/alor_probe',root/'data'):
        candidates.extend(base.glob('20*/'+name))
    return max(candidates,key=lambda x:(x.parent.name,str(x))) if candidates else None


def read_cache(path, ticker, day):
    raw=pd.read_parquet(path)
    required={'day','t','TRADENO','TRADEPRICE','QUANTITY','s'}
    if not required<=set(raw): raise ValueError('Unexpected ALOR probe cache schema')
    if not pd.api.types.is_integer_dtype(raw.TRADENO) or not pd.api.types.is_integer_dtype(raw.t):
        raise ValueError('Unsafe cached trade ID or time dtype')
    if 'SECID' in raw and not raw.SECID.eq(ticker).all(): raise ValueError('Cache ticker mismatch')
    if 'BOARDID' in raw and not raw.BOARDID.eq('TQBR').all(): raise ValueError('Cache board mismatch')
    z=raw.rename(columns={'TRADENO':'tradeno','TRADEPRICE':'price','QUANTITY':'quantity'})[p.COLS].copy()
    if not z.day.eq(day).all() or not pd.to_datetime(z.t,unit='ns',utc=True).dt.tz_convert(p.MSK).dt.strftime('%Y-%m-%d').eq(day).all():
        raise ValueError('Cache day mismatch')
    if z[['t','tradeno','price','quantity','s']].isna().any().any() or not z.s.isin([-1,1]).all() or not np.isfinite(z[['price','quantity']]).all().all() or not z[['price','quantity','tradeno']].gt(0).all().all(): raise ValueError('Invalid cached trade')
    _,quality=p.canonical(z)
    if quality['conflicting_ids'] or quality['duplicates']: raise ValueError('Cache contains repeated IDs')
    return z


def history_run(args,folder):
    base=args.moex_root or args.root/'data'; idx=local_index(base,args.tickers)
    today=datetime.now(p.MSK).date().isoformat()
    shared=sorted(set.intersection(*(set(idx[t]) for t in args.tickers)),reverse=True)
    days=args.dates or [d for d in shared if d<today][:max(args.days,10)]
    result={'source_root':str(base),'local_dates':{t:sorted(idx[t],reverse=True)[:30] for t in args.tickers},'requested_dates':args.dates,'days':{},'status':'INCOMPLETE'}
    alor=None; completed=0
    try:
        for day in days:
            if day>=today: raise ValueError('Use completed MSK dates only')
            row={}; result['days'][day]=row
            for ticker in args.tickers:
                item={'stage':'local_moex'}; row[ticker]=item
                try:
                    paths=idx[ticker].get(day,[])
                    if not paths:
                        item['status']='NO_LOCAL_MOEX'; continue
                    m,detail=read_local(paths,day,ticker); item['local_files']=detail
                    if m.empty: item['status']='NO_MOEX_ROWS'; continue
                    item['stage']='alor_history'
                    cache=cached_file(args.root,args.alor_cache,ticker,day)
                    if cache is not None:
                        a=read_cache(cache,ticker,day); item['alor_source']=str(cache)
                    else:
                        if alor is None:
                            token=p.read_cfg(args.root).get('ALOR_REFRESH_TOKEN')
                            if not token: raise ValueError('Missing ALOR_REFRESH_TOKEN (only needed for uncached ALOR history)')
                            alor=p.Alor(token)
                        a,meta=p.history(alor,ticker,day); item['alor_history']=meta; item['alor_source']='ALOR HTTP'; p.parquet(folder/f'{day}_{ticker}_alor.parquet',a,ticker)
                    if a.empty: item['status']='NO_ALOR_ROWS'; continue
                    item['stage']='comparison'
                    lot=args.lot_sizes.get(ticker)
                    if lot is None: raise ValueError('Supply --lot TICKER=SIZE for this ticker')
                    comp,_=p.compare(a,m,lot); item['comparison']=comp
                    # Coverage across whole files AND actual intersecting time span (partial files obvious).
                    start=max(int(a.t.min()),int(m.t.min())); end=min(int(a.t.max()),int(m.t.max()))
                    item['common_time_ns']=[start,end]
                    if end<start: item['status']='NO_COMMON_TIME'; continue
                    aa=a[a.t.between(start,end)]; mm=m[m.t.between(start,end)]
                    item['common_time_comparison'],_=p.compare(aa,mm,lot)
                    model=args.root/'models/mark_6'/ticker/f'{ticker}_strategy.json'
                    if model.is_file():
                        w=int(json.loads(model.read_text(encoding='utf-8-sig'))['window_trades'])
                        # Each source retains its own earlier warmup (no trimming to common interval).
                        item['raw_feature_comparison']=p.features_compare(a,m,w)
                    else: item['feature_status']='MODEL_METADATA_MISSING'
                    item['status']='COMPARED'; item['stage']='done'; item['note']='Local file coverage is not certified; bucket similarity is not exact identity.'
                except Exception as exc:
                    # No credentials in local validation; network exceptions use safe allowlist.
                    item['status']='ERROR'; item['error']=str(exc) if item['stage']=='local_moex' or isinstance(exc,ValueError) else p.safe_error(exc)
                finally: p.emit('LOCAL COMPARE',ticker,day,item['status'],item.get('error',''))
            p.write_json(folder/'history_summary.json',result)
            if all(x.get('status')=='COMPARED' for x in row.values()): completed+=1
            if not args.dates and completed>=args.days: break
        result['compared_days']=completed
        result['status']='COMPARED_NOT_CERTIFIED' if completed>=(len(args.dates) if args.dates else args.days) else 'INCOMPLETE'
        if not days: result['reason']='No shared completed raw trade dates. Use --moex-root pointing to your actual raw data directory.'
    finally:
        if alor is not None: alor.session.close()
        p.write_json(folder/'history_summary.json',result)
    return result


def ntp_stamp(ns):
    sec,frac=divmod(ns,NS); return struct.pack('!II',(sec+NTP_EPOCH)&0xffffffff,frac*2**32//NS)


def ntp_ns(raw,reference):
    sec,frac=struct.unpack('!II',raw); epoch=sec-NTP_EPOCH
    # NTP era nearest local date (works across 2036 rollover).
    epoch+=round((reference//NS-epoch)/2**32)*2**32
    return epoch*NS+frac*NS//2**32


def ntp_metrics(packet,request,t0,t3):
    if len(packet)<48 or packet[24:32]!=request[40:48] or packet[0]&7!=4 or packet[0]>>6==3 or not 1<=packet[1]<=15:
        raise ValueError('Invalid/unsynchronized NTP response')
    t1=ntp_ns(packet[32:40],t0); t2=ntp_ns(packet[40:48],t0)
    if t2<t1 or t3<t0: raise ValueError('Invalid NTP timestamp order')
    delay=(t3-t0)-(t2-t1)
    if delay<0: raise ValueError('Negative NTP network delay')
    # Positive means the local clock is ahead of reference.
    return {'local_minus_ntp_ms':((t0-t1)+(t3-t2))/2e6,'rtt_ms':delay/1e6,'network_half_rtt_ms':delay/2e6,'stratum':packet[1]}


def ntp_query(host):
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.settimeout(1.5); sock.connect((host,123)); packet=bytearray(48); packet[0]=0x23
        t0=time.time_ns(); mono=time.monotonic_ns(); packet[40:48]=ntp_stamp(t0); sock.send(packet)
        data=sock.recv(512); t3=time.time_ns()
        if abs((t3-t0)-(time.monotonic_ns()-mono))>20_000_000: raise ValueError('Local clock changed during NTP')
        return ntp_metrics(data,packet,t0,t3)


def clock_sample(alor,hosts):
    report={'ntp':{},'alor_server':[],'note':'Offsets local minus reference. ALOR HTTP time is whole seconds; bounds assume truncation and timestamp sampled during request.'}
    for host in hosts:
        rows=[]
        for _ in range(3):
            try: rows.append(ntp_query(host))
            except (OSError,ValueError) as exc: rows.append({'error':type(exc).__name__})
        valid=[r for r in rows if 'local_minus_ntp_ms' in r]; report['ntp'][host]={'samples':rows,'best':min(valid,key=lambda r:r['rtt_ms']) if valid else None}
    access=alor.access()
    for _ in range(5):
        try:
            t0=time.time_ns(); mono=time.monotonic_ns()
            r=alor.session.get(p.API+'/md/v2/time',headers={'Authorization':'Bearer '+access},timeout=(4,5),allow_redirects=False)
            t3=time.time_ns(); elapsed=time.monotonic_ns()-mono
            if r.status_code!=200: report['alor_server'].append({'http':r.status_code}); continue
            sec=r.json()
            if type(sec) is not int or abs(sec-t0//NS)>86400: raise ValueError('Unexpected server time')
            if abs((t3-t0)-elapsed)>20_000_000: raise ValueError('Local clock changed during HTTP')
            # s <= true server sample time < s+1s. Offset bound includes RTT.
            report['alor_server'].append({'rtt_ms':elapsed/1e6,'local_minus_server_lower_ms':(t0-(sec+1)*NS)/1e6,'local_minus_server_upper_ms':(t3-sec*NS)/1e6})
        except Exception as exc: report['alor_server'].append({'error':p.safe_error(exc)})
        time.sleep(.25)
    bounds=[r for r in report['alor_server'] if 'local_minus_server_lower_ms' in r]
    if bounds:
        lo=max(r['local_minus_server_lower_ms'] for r in bounds); hi=min(r['local_minus_server_upper_ms'] for r in bounds)
        report['alor_server_offset_interval_ms']=[lo,hi] if lo<=hi else None
    return report


def consensus(before,after):
    # At least two independent hosts, measured before and after. Refuse unstable corrections.
    offsets=[]
    for h,v in before['ntp'].items():
        a=v['best']; b=after['ntp'].get(h,{}).get('best')
        if a and b and max(a['rtt_ms'],b['rtt_ms'])<=200:
            offsets.extend([a['local_minus_ntp_ms'],b['local_minus_ntp_ms']])
    if len(offsets)<4 or max(offsets)-min(offsets)>100: return None
    return float(np.median(offsets))


def latency_stats(z,offset=None):
    if z.empty: return {'rows':0}
    if 'existing' in z: z=z[~z.existing]
    if z.empty: return {'rows':0}
    age=(z.received_ns.astype('int64')-z.t.astype('int64'))/1e6
    out={'rows':len(z),'age_time_ms':p.stats(age),'negative_age_rows':int((age<0).sum())}
    if offset is not None: out['ntp_corrected_age_time_ms']=p.stats(age-offset)
    if 'broker_timestamp' in z:
        # documented Unix milliseconds; no inferred units or offset fitting.
        b=pd.to_numeric(z.broker_timestamp,errors='coerce'); ok=b.between(10**12,10**13)&b.mod(1).eq(0)
        if ok.any():
            bt=b[ok].astype('int64')*10**6
            other=(z.loc[ok,'received_ns']-bt)/1e6
            out.update(age_timestamp_ms=p.stats(other),timestamp_minus_time_ms=p.stats((bt-z.loc[ok,'t'])/1e6))
            if offset is not None: out['ntp_corrected_age_timestamp_ms']=p.stats(other-offset)
    return out


def latency_run(args,folder):
    token=p.read_cfg(args.root).get('ALOR_REFRESH_TOKEN')
    if not token: raise ValueError('Missing ALOR_REFRESH_TOKEN')
    alor=p.Alor(token); report={'status':'STARTED','clock_note':'NTP estimates are diagnostic, not trusted execution time; no system clock changes.'}
    results={t:{} for t in args.tickers}
    try:
        p.emit('CLOCK BEFORE'); report['before']=clock_sample(alor,args.ntp); p.write_json(folder/'latency_summary.json',report)
        p.emit('WS START'); start_wall=time.time_ns(); start_mono=time.monotonic_ns()
        try: asyncio.run(p.ws_capture(alor.access(),args.tickers,args.seconds,results,False))
        except KeyboardInterrupt: report['interrupted']=True
        report['wall_minus_monotonic_change_ms']=((time.time_ns()-start_wall)-(time.monotonic_ns()-start_mono))/1e6
        for t,r in results.items():
            z=p.frame(r.get('ws_rows',[])); p.parquet(folder/f'{t}_alor_ws.parquet',z,t)
        p.emit('CLOCK AFTER'); report['after']=clock_sample(alor,args.ntp)
        offset=consensus(report['before'],report['after']) if abs(report['wall_minus_monotonic_change_ms'])<100 else None
        report['ntp_offset_estimate_ms']=offset; report['tickers']={}
        for t,r in results.items():
            z=p.frame(r.get('ws_rows',[])); item={k:v for k,v in r.items() if k!='ws_rows'}
            item.update(latency_stats(z,offset)); report['tickers'][t]=item
        report['status']='MEASURED_NOT_CERTIFIED' if all(r.get('rows',0) and r.get('ws_ack') and not r.get('ws_errors') for r in report['tickers'].values()) else 'INCOMPLETE'
    finally:
        alor.session.close(); p.write_json(folder/'latency_summary.json',report)
    return report


def saved_run(args,folder):
    """Re-examine captured WS timestamps, without retroactive clock correction."""
    report={'source':str(args.saved_ws),'status':'INCOMPLETE','note':'Historical local clock offset is unknown; no current NTP correction applied to old captures.','tickers':{}}
    idx=local_index(args.moex_root or args.root/'data',args.tickers)
    for t in args.tickers:
        item={}; report['tickers'][t]=item
        try:
            path=args.saved_ws/f'{t}_alor_ws.parquet'; raw=pd.read_parquet(path)
            if not {'t','received_ns','existing','TRADENO','TRADEPRICE','QUANTITY','s','day'}<=set(raw): raise ValueError('Missing captured WS columns')
            if not all(pd.api.types.is_integer_dtype(raw[k]) for k in ('t','received_ns','TRADENO')): raise ValueError('Unsafe timestamp/ID dtype')
            item.update(latency_stats(raw)); z=raw.rename(columns={'TRADENO':'tradeno','TRADEPRICE':'price','QUANTITY':'quantity'}); z=z[~z.existing]
            item['local_moex']={}
            for day,a in z.groupby('day'):
                paths=idx[t].get(day,[])
                if not paths: item['local_moex'][day]={'status':'NO_LOCAL_MOEX'}; continue
                m,detail=read_local(paths,day,t)
                m=m[m.t.between(int(a.t.min()),int(a.t.max()))]
                if not len(m): item['local_moex'][day]={'status':'NO_COMMON_TIME'}; continue
                c,_=p.compare(a,m,args.lot_sizes[t]); item['local_moex'][day]={'status':'COMPARED','comparison':c,'files':detail,'note':'MOEX restricted to first–last captured WS event time; completeness not certified.'}
            item['status']='ANALYZED' if item.get('rows',0) else 'NO_LIVE_ROWS'
        except Exception as exc: item['status']='ERROR'; item['error']=str(exc)
        p.emit('SAVED WS',t,item['status'])
    if all(x['status']=='ANALYZED' for x in report['tickers'].values()): report['status']='MEASURED_NOT_CERTIFIED'
    p.write_json(folder/'saved_ws_summary.json',report); return report


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path('.')); ap.add_argument('--mode',choices=['history','latency','saved'],required=True); ap.add_argument('--tickers',nargs='+',default=['GAZP','ROSN']); ap.add_argument('--days',type=int,default=3); ap.add_argument('--dates',nargs='+'); ap.add_argument('--moex-root',type=Path); ap.add_argument('--alor-cache',type=Path,nargs='*',default=[]); ap.add_argument('--lot',nargs='*',default=[]); ap.add_argument('--saved-ws',type=Path); ap.add_argument('--seconds',type=int,default=90); ap.add_argument('--ntp',nargs='+',default=['time.windows.com','time.google.com']); args=ap.parse_args()
    args.root=args.root.resolve(); args.tickers=list(dict.fromkeys(t.upper() for t in args.tickers)); args.lot_sizes={'GAZP':10,'ROSN':1}
    if not all(re.fullmatch(r'[A-Z0-9_]+',t) for t in args.tickers) or not 1<=args.days<=30 or not 1<=args.seconds<=600: ap.error('Invalid arguments')
    try:
        for entry in args.lot:
            t,n=entry.split('='); n=int(n)
            if n<=0: raise ValueError
            args.lot_sizes[t.upper()]=n
        if args.dates: args.dates=list(dict.fromkeys(datetime.strptime(d,'%Y-%m-%d').date().isoformat() for d in args.dates))
    except ValueError: ap.error('Invalid --lot or --dates')
    if args.mode=='saved' and args.saved_ws is None: ap.error('--saved-ws required in saved mode')
    folder=args.root/'data/diagnostics/alor_verify'/datetime.now(p.MSK).strftime('%Y%m%d_%H%M%S_%f'); folder.mkdir(parents=True); p.emit('REPORT',folder)
    try: result={'history':history_run,'latency':latency_run,'saved':saved_run}[args.mode](args,folder)
    except KeyboardInterrupt: p.emit('Interrupted; saved reports retained'); return 130
    except Exception as exc: p.emit('ERROR',p.safe_error(exc)); return 1
    p.emit('RESULT',result['status'],folder); return 0 if result['status'] in ('COMPARED_NOT_CERTIFIED','MEASURED_NOT_CERTIFIED') else 1

if __name__=='__main__': raise SystemExit(main())
