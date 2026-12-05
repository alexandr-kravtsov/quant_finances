"""BCS intent bridge, deliberately NOT armed by the paper terminal.

Uses the existing BCSExecutor transport and documented shares (not lots) in
orderQuantity. A verified account snapshot must be supplied by a future
broker integration. No optimistic fills, no blind retries, no auto-resume.
"""
from dataclasses import dataclass
from pathlib import Path
import sqlite3, uuid, time, math, json
from src.agents.executor.sizing import whole_lots

@dataclass(frozen=True)
class BrokerSnapshot:
    ticker: str
    signed_shares: int
    active_orders: int
    available_cash: float
    ask: float
    bid: float
    lot_size: int
    observed_ns: int
    market_open: bool
    short_allowed: bool=False

class Outbox:
    def __init__(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(path,timeout=10);self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('''CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, event_id TEXT UNIQUE NOT NULL, ticker TEXT NOT NULL, shares INTEGER NOT NULL, state TEXT NOT NULL, result TEXT, created_ns INTEGER NOT NULL)''');self.db.commit()
    def pending(self,ticker):
        return self.db.execute("SELECT id,event_id,shares,state FROM orders WHERE ticker=? AND state NOT IN ('FILLED','REJECTED','CANCELLED')",(ticker,)).fetchall()
    def create(self,event_id,ticker,shares):
        id=str(uuid.uuid4())
        with self.db:self.db.execute('INSERT INTO orders VALUES (?,?,?,?,?,?,?)',(id,event_id,ticker,shares,'SUBMITTING',None,time.time_ns()))
        return id
    def set(self,id,state,result=None):
        with self.db:self.db.execute('UPDATE orders SET state=?,result=? WHERE id=?',(state,json.dumps(result,default=str),id))
    def close(self):self.db.close()

class BCSBridge:
    def __init__(self,outbox,executor,approved=False):
        self.outbox=outbox;self.executor=executor;self.approved=approved
    def submit_delta(self,event_id,snapshot,expected_shares,target_side,budget,fee_rate,decision_ns):
        """One leg only. Returns UUID; status must be reconciled before another leg.
        expected_shares must come from an independently reconciled durable fill ledger.
        A marketable limit caps buy price; shorts are explicitly broker-authorized.
        """
        if not self.approved:raise RuntimeError('LIVE not approved')
        s=snapshot;now=time.time_ns()
        if not s.market_open or not (0<=now-decision_ns<=5e9 and 0<=now-s.observed_ns<=5e9):raise RuntimeError('Stale intent or broker snapshot')
        if s.active_orders or s.signed_shares!=expected_shares or self.outbox.pending(s.ticker):raise RuntimeError('Reconciliation required')
        if s.lot_size<1 or s.signed_shares%s.lot_size:raise RuntimeError('Invalid broker lot/position')
        if not all(math.isfinite(x) and x>0 for x in (s.ask,s.bid)) or s.ask<s.bid:raise RuntimeError('Invalid BBO')
        if target_side not in (-1,0,1):raise ValueError('Invalid side')
        current=(s.signed_shares>0)-(s.signed_shares<0)
        if current==target_side:return None
        if current: delta=-s.signed_shares # close first; never mix close/open
        else:
            if target_side<0 and not s.short_allowed:raise RuntimeError('Short not enabled by broker')
            cap=min(budget,s.available_cash) if target_side>0 else budget
            # Conservative ask-based short notional; no leverage multiplier.
            delta=target_side*whole_lots(cap,s.ask,s.lot_size,fee_rate)*s.lot_size
        if not delta:return None
        if not self.executor.is_live:raise RuntimeError('BCS bridge requires real executor (mock in tests)')
        from live.bcs_models import BCSOrder
        id=self.outbox.create(event_id,s.ticker,delta)
        order=BCSOrder(ticker=s.ticker,side='buy' if delta>0 else 'sell',lots=abs(delta)//s.lot_size,shares=abs(delta),price=s.ask if delta>0 else s.bid,order_type='limit',client_order_id=id,reason='mark6_target',class_code='TQBR')
        try:result=self.executor.submit(order)
        except Exception:
            self.outbox.set(id,'UNKNOWN');raise
        self.outbox.set(id,'ACKNOWLEDGED' if result.ok else 'UNKNOWN',{'broker_id':result.order_id,'status':result.status})
        return id
    def query(self,id):
        """Fetch with original UUID, not broker exchange order ID. Never infers fills from ack."""
        r=self.executor.get_order_status(id)
        if not r.ok: self.outbox.set(id,'UNKNOWN'); return None
        body=r.raw;rows=body.get('data',[]) if isinstance(body,dict) else []
        if not rows or not all(isinstance(x,dict) for x in rows):self.outbox.set(id,'UNKNOWN');return None
        # Query returns an array of status reports. Take latest by documented transactionTime;
        # ambiguous or inconsistent response is left UNKNOWN.
        try:
            from datetime import datetime
            row=max(rows,key=lambda x:datetime.fromisoformat(x['transactionTime'].replace('Z','+00:00')))
            status=str(row['orderStatus']); qty=float(row['executedQuantity']); total=float(row['orderQuantity'])
            if not (math.isfinite(qty) and 0<=qty<=total and qty.is_integer()):raise ValueError('Invalid executed qty')
            state={'0':'ACKNOWLEDGED','1':'PARTIAL','2':'AWAITING_RECONCILIATION','4':'AWAITING_RECONCILIATION','8':'AWAITING_RECONCILIATION'}.get(status,'UNKNOWN')
            self.outbox.set(id,state,{'order_status':status,'executed_shares':qty,'average_price':row.get('averagePrice')});return {'state':state,'executed_shares':int(qty),'average_price':row.get('averagePrice'),'order_status':status}
        except Exception:self.outbox.set(id,'UNKNOWN');return None
