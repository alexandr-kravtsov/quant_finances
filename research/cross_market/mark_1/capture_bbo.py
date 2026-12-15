"""Read-only ALOR orderbook capture. No order endpoint. No historical reconstruction.
Store raw size units and actual receive clock bounds. Verify units before BBO use.
"""
from pathlib import Path
import argparse,json,time,uuid,csv
import pandas as pd
from .core import NS

def parse_book(d,receive_ns,uncertainty_ns):
    if type(d.get('existing')) is not bool:raise ValueError('Missing snapshot flag')
    ms=d.get('ms_timestamp',d.get('msTimestamp'))
    if type(ms) is not int or ms<=0:raise ValueError('Invalid event timestamp')
    t=ms*1_000_000;available=receive_ns+uncertainty_ns
    if t>available:raise ValueError('Event outside clock bounds')
    bids=d['bids'];asks=d['asks'];bid=max(bids,key=lambda x:x['price']) if bids else None;ask=min(asks,key=lambda x:x['price']) if asks else None
    valid=bool(bid and ask and float(bid['price'])>0 and float(ask['price'])>=float(bid['price']) and bid['volume']>0 and ask['volume']>0)
    day=pd.Timestamp(t,unit='ns',tz='UTC').tz_convert('Europe/Moscow').date().isoformat()
    return dict(session=day,event_ns=t,available_ns=available,received_ns=receive_ns,clock_uncertainty_ns=uncertainty_ns,existing=d['existing'],valid=valid,bid=None if bid is None else bid['price'],ask=None if ask is None else ask['price'],bid_size=None if bid is None else bid['volume'],ask_size=None if ask is None else ask['volume'])

def capture(root,pair,boards,out,seconds):
    import websocket
    from live.mark6_alor_probe import Alor,read_cfg,WS
    from src.agents.executor.alor_tape import PaperClock,clock_metadata
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    token=read_cfg(root).get('ALOR_REFRESH_TOKEN');assert token,'ALOR_REFRESH_TOKEN missing'
    alor=Alor(token);ws=None;files={};writers={};acks=set();seen={};status='ERROR';why=None
    symbols=[pair,pair+'F'];keys={str(uuid.uuid4()):tk for tk in symbols};counts={tk:0 for tk in symbols};clock=None
    try:
        clock=PaperClock(root);ws=websocket.create_connection(WS,timeout=5);access=alor.access()
        for guid,tk in keys.items():
            ws.send(json.dumps(dict(opcode='OrderBookGetAndSubscribe',exchange='MOEX',code=tk,instrumentGroup=boards[symbols.index(tk)],depth=1,format='Simple',frequency=25,guid=guid,token=access)))
        start=time.monotonic();end=start+seconds
        while time.monotonic()<end:
            if time.monotonic()-start>10 and len(acks)!=len(keys):raise RuntimeError('Missing subscription ACK')
            try:msg=ws.recv()
            except websocket.WebSocketTimeoutException:continue
            now=clock.now();m=json.loads(msg)
            if 'httpCode' in m and 'data' not in m:
                guid=m.get('requestGuid',m.get('guid'));code=int(m['httpCode'])
                if guid in keys:
                    if code!=200:raise RuntimeError('Subscription HTTP '+str(code))
                    acks.add(guid)
                continue
            guid=m.get('guid')
            if guid not in keys or 'data' not in m:continue
            tk=keys[guid];d=m['data'];r=parse_book(d,now,clock.uncertainty_ns)
            if guid not in acks:raise RuntimeError('Data before ACK')
            if r['existing']:continue
            if tk not in files:
                files[tk]=(out/(tk+'.csv')).open('w',newline='',encoding='utf-8');writers[tk]=csv.DictWriter(files[tk],fieldnames=list(r));writers[tk].writeheader()
            writers[tk].writerow(r);counts[tk]+=1
        status='FINISHED' if len(acks)==len(keys) and all(counts.values()) else 'INCOMPLETE'
    except KeyboardInterrupt:status='INTERRUPTED'
    except Exception as exc:why=type(exc).__name__ # never log auth or server bodies
    finally:
        for f in files.values():f.close()
        if ws:ws.close()
        alor.session.close();report=dict(status=status,error_type=why,pair=pair,boards=boards,counts=counts,acks=len(acks),size_units_verified=False,clock=None if clock is None else clock_metadata(clock),note='Only live snapshots; no complete history guarantee; verify timestamp, size units and board, no orders. Invalid book rows retained.')
        (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--pair',choices=['GAZP','SBER'],required=True);p.add_argument('--stock-board',required=True);p.add_argument('--future-board',required=True);p.add_argument('--out',required=True);p.add_argument('--seconds',type=int,default=300);a=p.parse_args();capture(a.root,a.pair,[a.stock_board,a.future_board],a.out,a.seconds)
