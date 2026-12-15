"""Process-wide pacing for read-only ALOR requests. No order transport.
Retries only idempotent data GETs or token exchange; no retry on invalid credentials.
"""
import math
import random
import time
from threading import Lock, Event
from email.utils import parsedate_to_datetime
from datetime import timezone
import requests

class ReadGate:
    def __init__(self,spacing=.5,attempts=6,max_wait=120.):
        self.lock=Lock(); self.next_at=0.; self.spacing=spacing; self.attempts=attempts; self.max_wait=max_wait
    @staticmethod
    def retry_after(response):
        raw=getattr(response,'headers',{}).get('Retry-After')
        if raw is None:return 0.
        try: v=float(raw)
        except (ValueError,TypeError):
            try:
                dt=parsedate_to_datetime(raw)
                if dt.tzinfo is None:dt=dt.replace(tzinfo=timezone.utc)
                v=dt.timestamp()-time.time()
            except (ValueError,TypeError,OverflowError):return 0.
        return max(0.,v) if math.isfinite(v) else 0.
    def call(self,request,stop=None,on_retry=None):
        stop=stop if stop is not None else Event()
        for attempt in range(self.attempts):
            while not self.lock.acquire(timeout=.1):
                if stop.is_set():raise RuntimeError('ALOR request cancelled')
            try:
                delay=max(0.,self.next_at-time.monotonic())
                if delay>self.max_wait:raise RuntimeError('ALOR cooldown exceeds retry budget; retry later')
                if stop.wait(delay):raise RuntimeError('ALOR request cancelled')
                response=None; reason=None
                try:
                    response=request()
                    if response.status_code in (429,500,502,503,504):reason=f'HTTP {response.status_code}'
                except (requests.Timeout,requests.ConnectionError) as exc:
                    reason=type(exc).__name__
                self.next_at=time.monotonic()+self.spacing
                if reason is None:return response
                wait=max(self.retry_after(response) if response is not None else 0.,min(30.,2.**attempt)+random.uniform(0,.25))
                self.next_at=max(self.next_at,time.monotonic()+wait)
                if on_retry:on_retry(reason,attempt+1,wait)
                if attempt+1==self.attempts or wait>self.max_wait:
                    raise RuntimeError(f'ALOR read retry exhausted: {reason}; cooldown {wait:.1f}s')
            finally:self.lock.release()
        raise AssertionError('unreachable')

GATE=ReadGate()
