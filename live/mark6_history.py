"""Append-only paper telemetry; no trading decisions are made here."""
import json
import math
import numpy as np
from pathlib import Path
import pandas as pd

def _json_value(value):
    """Convert telemetry only; preserve integer IDs and ns timestamps exactly.

    Missing/non-finite observations become JSON null, never strings or zero.
    Unknown types still fail explicitly rather than silently corrupting history.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f'Unsupported telemetry type: {type(value).__name__}')

class History:
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
    def write(self,item):
        line = json.dumps(_json_value(item), ensure_ascii=False, allow_nan=False) + '\n'
        with self.path.open('a',encoding='utf-8') as f:
            f.write(line)
    def tape(self,z,received_ns,**context):
        if z.empty:return
        rows=[[str(d),int(t),int(i),float(p),float(q),int(s)] for d,t,i,p,q,s in z[['day','t','tradeno','price','quantity','s']].itertuples(index=False,name=None)]
        self.write(dict(kind='raw_batch',received_ns=received_ns,columns=['day','t','tradeno','price','quantity','s'],rows=rows,**context))

def read_events(path,kind=None):
    """Ignore only an unfinished final line during concurrent append."""
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.endswith('\n'):break
            row=json.loads(line)
            if kind is None or row.get('kind')==kind:yield row

def events_csv(path,kind):
    return pd.DataFrame(read_events(path,kind)).to_csv(index=False).encode('utf-8-sig')

def fills_csv(path):
    return events_csv(path,'paper_fill')

def session_stats(book,baseline,fill_start,fee_start):
    pnl=book.equity()-baseline
    return dict(session_pnl=pnl,session_pnl_pct=100*pnl/baseline if baseline>0 else None,session_fills=len(book.fills)-fill_start,session_fees=book.fees-fee_start)
