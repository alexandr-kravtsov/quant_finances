"""Independent research replay; baseline parity is mandatory before overlay evaluation.
Core Mark 6.4 is never edited. Fees and accounting reproduce its historical semantics.
"""
import numpy as np
import pandas as pd
from numba import njit
from .data import eligible, part

# Feature columns passed to the kernel, all known at signal time.
COLS=('p_down','p_flat','p_up','mu_bps','pred_rv','prob_long','prob_short','pred_abs')
DEFAULT=dict(threshold=.1,step=.5,band=0.,edge=0.,risk=1.,decay=1.)
# action categories: 1 entry, 2 increase, 3 reverse, 4 reduce, 5 close.
@njit(cache=False)
def kind(old,target):
    if abs(target-old)<1e-12: return 0
    if old==0.: return 1
    if target==0.: return 5
    if old*target<0.: return 3
    return 2 if abs(target)>abs(old) else 4

@njit(cache=False)
def meta_features(x,w,target,cost):
    d=target-w
    return np.array([x[0],x[1],x[2],x[3],np.log(max(x[4],1e-12)),x[5],x[6],x[7],w,target,d,abs(d),d*x[3],d*x[3]-(cost/2)*abs(d)])

@njit(cache=False)
def meta_prob(x,w,target,cost,coef):
    a=meta_features(x,w,target,cost)
    z=coef[0]
    for i in range(len(a)): z+=coef[i+1]*a[i]
    return 1./(1.+np.exp(-max(-40.,min(40.,z))))

@njit(cache=False)
def score(x,w,target,cost,overlay,coef,ref):
    if overlay==1: return x[4]
    if overlay==2: return abs(x[2]-x[0])*(1.-x[1])*max(0.,np.sign(target)*x[3])
    if overlay==3: return np.sqrt(max(x[4],0.))*abs(x[2]-x[0])*(1.-x[1])*max(0.,np.sign(target)*x[3])
    if overlay==4: return x[5] if target>0 else x[6]
    if overlay==5: return (target-w)*x[3]-(cost/2)*abs(target-w)
    if overlay==7: return meta_prob(x,w,target,cost,coef)
    return 1.

# columns: w, proposal, target, qty before/after, price, equity before/after, gross mark, fee,
# action, rejected, score, mandatory, source index (day end=-1), day index
RCOLS=('w_before','proposal','target','qty_before','qty_after','price','equity_before','equity','mark_pnl','fee','action','rejected','score','mandatory','source_i','day_i')
@njit(cache=True)
def kernel(ts,et,px,last,sig,mu,starts,h,scores,X,mode,scale,threshold,step,band,edge,risk,cost,overlay,cut,scope,deny,coef,ref):
    n=len(px); R=np.zeros((n+len(starts)-1,16),np.float64)
    eq=1e6; krow=0; fee_rate=cost/20000.
    for k in range(len(starts)-1):
        a,b=starts[k],starts[k+1]; prev=px[a]; qty=0.; intended=0.; expiry=-1.; last_proposal=0.
        for i in range(a,b):
            p=px[i]; pnl=qty*(p-prev); eq+=pnl; prev=p
            if eq<=0 or not np.isfinite(eq): raise ValueError('Invalid equity')
            w=qty*p/eq; s=scores[i]/scale; side=np.sign(s); target=intended; mandatory=False
            if mode==0:
                if qty!=0 and et[i]>=expiry: target=0.; mandatory=True
                elif qty==0 and abs(s)>=threshold: target=side; expiry=et[i]+h
            elif mode==1:
                if abs(s)>=threshold: target=side
            elif mode==2:
                if abs(s)>=threshold:
                    if qty==0: target=side
                    elif qty*side<0: target=0.
            elif mode==3 or mode==4:
                desired=0. if abs(s)<threshold else min(1.,max(-1.,s))
                target=min(1.,max(-1.,np.round(desired/step)*step))
                if abs(target-intended)<band: target=intended
            elif mode==5:
                best=w*mu[i]-risk*w*w
                for j in range(int(round(2/step))+1):
                    cand=-1.+j*step
                    if abs(cand-w)<band: continue
                    extra=0.
                    if overlay==5:
                        # Adaptive safety margin; the original transaction-cost term is applied ONCE.
                        magnitude=X[i,7]
                        extra=cut*max(.25,min(4.,cost/max(magnitude,1.))) if np.isfinite(magnitude) else cut
                    value=cand*mu[i]-(cost/2.+edge+extra)*abs(cand-w)-risk*cand*cand
                    if value>best+1e-12: best=value; target=cand
            elif mode==6: target=0.
            else: target=1.
            proposal=target; act=kind(intended,target); reject=0.; sc=np.nan
            # Never veto reduction, normal closure, timed exit or end-of-day liquidation.
            # Scope bit flags: 1 entry, 2 increase, 4 reverse. All = 7.
            controlled=(act==1 and scope&1!=0) or (act==2 and scope&2!=0) or (act==3 and scope&4!=0)
            if overlay!=0 and not (overlay==5 and mode==5) and controlled and not mandatory:
                x=X[i]
                if overlay==6 and cut!=0.:
                    # No resize from changing volatility alone on repeated identical request.
                    if abs(proposal-last_proposal)<1e-12 and qty!=0 and np.sign(proposal)==np.sign(qty): target=intended
                    elif np.isfinite(x[4]) and x[4]>0:
                        ratio=min(1.,max(.2,ref/np.sqrt(x[4])))
                        target=np.sign(proposal)*max(.1,np.round(abs(proposal)*ratio**cut/.1)*.1)
                        target=np.sign(proposal)*min(abs(proposal),abs(target))
                        if act==2 and abs(target)<abs(intended): target=intended
                    else: target=intended; reject=1.
                elif overlay!=6:
                    sc=score(x,w,proposal,cost,overlay,coef,ref)
                    if not np.isfinite(sc) or sc<cut:
                        reject=1.; target=intended
                        if act==3 and deny==1: target=0.
                        # One reduction on a new opposite proposal, not repeated each tick.
                        if act==3 and deny==2 and abs(proposal-last_proposal)>1e-12: target=intended*.5
            last_proposal=proposal
            before=eq; old=qty; fee=0.
            if abs(target-intended)>1e-12:
                new=target*eq/p; notional=abs((new-qty)*p)
                if notional>1e-7:
                    fee=notional*fee_rate; eq-=fee; qty=new; intended=target
            R[krow,0]=w; R[krow,1]=proposal; R[krow,2]=intended; R[krow,3]=old
            R[krow,4]=qty; R[krow,5]=p; R[krow,6]=before; R[krow,7]=eq
            R[krow,8]=pnl; R[krow,9]=fee; R[krow,10]=act; R[krow,11]=reject
            R[krow,12]=sc; R[krow,13]=mandatory; R[krow,14]=i; R[krow,15]=k
            krow+=1
        p=last[k]; pnl=qty*(p-prev); eq+=pnl; before=eq; old=qty; fee=abs(qty*p)*fee_rate; eq-=fee
        R[krow,0]=qty*p/max(before,1e-12); R[krow,3]=old; R[krow,5]=p
        R[krow,6]=before; R[krow,7]=eq; R[krow,8]=pnl; R[krow,9]=fee
        R[krow,10]=5. if old!=0 else 0.; R[krow,12]=np.nan; R[krow,13]=1.
        R[krow,14]=-1.; R[krow,15]=k; krow+=1
        if eq<=0 or not np.isfinite(eq): raise ValueError('Invalid equity at day end')
    return R

def prepare_replay(b,period,forecast=None):
    f=part(b,period); arr,diag=b['core'].prepare(f,max_wait=b['wait']); q=eligible(f,b['wait'])
    assert len(q)==len(arr[0]); np.testing.assert_allclose(q.entry_price,arr[2]); np.testing.assert_allclose(q.p_up-q.p_down,arr[4]); np.testing.assert_allclose(q.mu_bps,arr[5])
    if forecast is not None:
        extra=[c for c in forecast.columns if c not in q.columns and c!='ts']
        q=q.merge(forecast[['ts']+extra],on='ts',how='left',validate='one_to_one',sort=False)
    for c in COLS:
        if c not in q: q[c]=np.nan
    X=q[list(COLS)].to_numpy(float)
    p=DEFAULT|b['cfg']['params']; mode=b['core'].MODENO[b['cfg']['mode']]
    scores=b['core'].active_average(arr[0],arr[4],arr[6],arr[7],p['decay']) if mode==4 else arr[4]
    return dict(b=b,period=period,q=q,arr=arr,diag=diag,X=X,mode=mode,scores=scores,p=p,dates=b['dates'][period])

def run(ctx,cost=6.,overlay=0,cut=0.,scope=7,deny=0,coef=None,ref=1.,detail=False):
    b=ctx['b']; q=ctx['q']; p=ctx['p']; a=ctx['arr']; diag=ctx['diag']; dates=ctx['dates']
    coef=np.zeros(15) if coef is None else np.asarray(coef,float)
    R=kernel(*a,ctx['scores'],ctx['X'],ctx['mode'],max(float(b['cfg']['scale']),1e-9),p['threshold'],p['step'],p['band'],p['edge'],p['risk'],float(cost),int(overlay),float(cut),int(scope),int(deny),coef,float(ref))
    # vectorized daily and fill ledgers; loop only completed fills to allocate episode PnL.
    event=R[:,14]>=0; day_end=~event; ids=R[:,14].astype(int); dayids=R[:,15].astype(int)
    change=np.abs(R[:,4]-R[:,3])>1e-12
    if len(R):
        assert np.isfinite(R[:,7]).all()
        end_eq=R[day_end,7]; daily=pd.Series(end_eq/np.r_[1e6,end_eq[:-1]]-1,index=diag['eligible_dates']).reindex(dates,fill_value=0.)
        final=R[-1,7]; peak=np.maximum.accumulate(np.r_[1e6,R[:,7]]); dd=float(np.min(np.r_[1e6,R[:,7]]/peak-1))
    else: daily=pd.Series(0.,index=dates); final=1e6; dd=0.
    fidx=np.flatnonzero(change); fs=[]; es=[]; open_ep=None; fee_rate=cost/20000.; basis=0.
    for j in fidx:
        row=R[j]; old,new,p0,before,fee=row[3],row[4],row[5],row[6],row[9]; idx=int(row[14]); day=diag['eligible_dates'][int(row[15])]
        if idx>=0: z=q.iloc[idx]; t=z.entry_ts; st=z.ts
        else:
            end_i=a[6][int(row[15])+1]-1; t=q.iloc[end_i].session_end; st=pd.NaT
        closing=old!=0 and (new==0 or old*new<0); opening=new!=0 and (old==0 or old*new<0)
        cf=abs(old*p0)*fee_rate if closing else 0.
        if closing:
            assert open_ep is not None
            open_ep['fees']+=cf; net=before-cf-open_ep['initial_equity']; gross=net+open_ep['fees']
            e=dict(open_ep,exit_ts=t,net=net,gross=gross,duration_sec=(t-open_ep['entry_ts']).total_seconds(),reason='day_end' if idx<0 else 'reverse' if new!=0 else 'close',exit_row=j)
            if detail:
                path=R[open_ep['entry_row']:j,7]-open_ep['initial_equity']; path=np.r_[0.,path,before-open_ep['initial_equity'],net]
                e['mae_sampled']=float(path.min()); e['mfe_sampled']=float(path.max())
                e['max_abs_exposure']=float(np.max(np.abs(R[open_ep['entry_row']:j,4]*R[open_ep['entry_row']:j,5]/R[open_ep['entry_row']:j,7]))) if j>open_ep['entry_row'] else 0.
            es.append(e); open_ep=None
        if opening:
            open_ep=dict(day=day,entry_ts=t,signal_ts=st,side='long' if new>0 else 'short',initial_equity=before-cf,fees=fee-cf,entry_row=j,entry_notional=abs(new*p0))
        elif not closing and old!=0: open_ep['fees']+=fee
        if detail:
            basis_before=basis; realized=0.; closed=0.
            if old!=0 and (new==0 or old*new<0 or abs(new)<abs(old)):
                closed=abs(old) if new==0 or old*new<0 else abs(old)-abs(new)
                realized=np.sign(old)*closed*(p0-basis)
            if old==0 or old*new<0: basis=p0
            elif new==0: basis=0.
            elif abs(new)>abs(old): basis=(abs(old)*basis+(abs(new)-abs(old))*p0)/abs(new)
            action='entry' if old==0 else 'day_end' if idx<0 else 'close' if new==0 else 'reverse' if old*new<0 else 'increase' if abs(new)>abs(old) else 'reduce'
            fs.append(dict(replay_row=j,day=day,ts=t,signal_ts=st,price=p0,realized_gross=realized,net_cash_contribution=realized-fee,closed_qty=closed,basis_before=basis_before,basis_after=basis,qty_before=old,qty_after=new,delta=new-old,turnover=abs((new-old)*p0),fee=fee,equity=row[7],target=row[2],proposal=row[1],action=action,close_fee=cf,opening_fee=fee-cf if opening else 0.))
    assert open_ep is None
    E=pd.DataFrame(es); F=pd.DataFrame(fs)
    net=E.net.to_numpy() if len(E) else np.array([]); gross_e=E.gross.to_numpy() if len(E) else np.array([])
    gross=float(R[:,8].sum()); fees=float(R[:,9].sum()); turnover=float(np.sum(np.abs((R[:,4]-R[:,3])*R[:,5])))
    np.testing.assert_allclose(final,1e6+gross-fees,rtol=1e-10,atol=.02); np.testing.assert_allclose(net.sum(),final-1e6,atol=.02); np.testing.assert_allclose(gross_e.sum(),gross,atol=.02)
    m=b['core'].daily_metrics(daily.to_numpy(),dates)
    losses=-net[net<0].sum(); wins=net[net>0].sum()
    m.update(total_return=final/1e6-1,gross=gross,fees=fees,net=final-1e6,turnover_rub=turnover,turnover=turnover/1e6,fills=len(fidx),episodes=len(E),expectancy=float(net.mean()) if len(net) else np.nan,gross_expectancy=float(gross_e.mean()) if len(net) else np.nan,pf=wins/losses if losses>0 else np.inf if wins>0 else np.nan,drawdown=dd,win_rate=float((net>0).mean()) if len(net) else np.nan,traded_days=len(set(dayids[fidx])),signals=len(q),raw_signals=diag['raw_events'],proposed_changes=int((R[:,10]>0)[event].sum()),rejected=int(R[:,11].sum()),gross_positive_net_nonpositive=int(((gross_e>0)&(net<=0)).sum()),active_events=int(((R[:,4]!=0)&event).sum()))
    D=pd.DataFrame({'day':dates,'return':daily.to_numpy(),'equity':1e6*(1+daily).cumprod().to_numpy()})
    daykey=np.asarray(diag['eligible_dates'],dtype=object)[dayids] if len(R) else np.array([],dtype=object)
    ag=pd.DataFrame(dict(day=daykey,gross=R[:,8],fees=R[:,9],fills=change.astype(int),turnover_rub=np.abs((R[:,4]-R[:,3])*R[:,5]))).groupby('day').sum()
    D=D.merge(ag,on='day',how='left'); D[['gross','fees','fills','turnover_rub']]=D[['gross','fees','fills','turnover_rub']].fillna(0)
    D['net']=D.gross-D.fees; D['episodes']=D.day.map(E.groupby('day').size() if len(E) else {}).fillna(0).astype(int)
    if detail:
        if len(F):
            np.testing.assert_allclose(F.realized_gross.sum(),gross,atol=.02); np.testing.assert_allclose(F.net_cash_contribution.sum(),final-1e6,atol=.02)
        # Join causal attributes to fills and episode entries, not future PnL into features.
        joincols=['ts','p_down','p_flat','p_up','mu_bps','regime','kmeans','dbscan','pred_rv','pred_abs','prob_long','prob_short']
        z=q[[c for c in joincols if c in q]].rename(columns={'ts':'signal_ts'}); assert z.signal_ts.is_unique
        if len(F): F=F.merge(z,on='signal_ts',how='left',validate='many_to_one'); F['at_or_after_23']=F.ts.dt.tz_convert('Europe/Moscow').dt.hour>=23
        if len(E): E=E.merge(z,on='signal_ts',how='left',validate='many_to_one'); E['confidence']=(E.p_up-E.p_down).abs(); E['gross_bps_equity']=1e4*E.gross/E.initial_equity; E['net_bps_equity']=1e4*E.net/E.initial_equity
        events=pd.DataFrame(R[event],columns=RCOLS); events['ts']=q.ts.to_numpy(); events['entry_ts']=q.entry_ts.to_numpy()
    else: events=None
    return m,D,F,E,events

def assert_parity(ctx,m,daily,cost=6.,published=True):
    b=ctx['b']; p=b['cfg']; ref,rd,_,_=b['core'].simulate(ctx['arr'],p['mode'],scale=p['scale'],cost=cost,**p['params'])
    for k in ('total_return','gross','fees','turnover','fills','episodes','expectancy','pf','drawdown','active_events','win_rate'):
        np.testing.assert_allclose(m[k],ref[k],rtol=1e-8,atol=.02 if k in ('gross','fees','expectancy') else 1e-8,equal_nan=True,err_msg=f'core parity {b["ticker"]} {ctx["period"]} {k}')
    expected=pd.Series(rd,index=ctx['diag']['eligible_dates']).reindex(ctx['dates'],fill_value=0.)
    np.testing.assert_allclose(daily['return'],expected,rtol=1e-8,atol=1e-10)
    if published and cost==6.:
        r=b['refs'][b['refs'].period.eq(ctx['period'])]; assert len(r)==1
        for k in ('total_return','gross','fees','fills','episodes'):
            np.testing.assert_allclose(m[k],r.iloc[0][k],rtol=2e-6,atol=.05 if k in ('gross','fees') else 2e-7,err_msg=f'published parity {b["ticker"]} {ctx["period"]} {k}')
        d=b['daily_ref']; d=d[d.configuration.eq(p['name'])&d.period.eq(ctx['period'])&d.cost.eq(cost)&d.max_entry_wait.eq(b['wait'])].sort_values('day')
        assert d.day.tolist()==daily.day.tolist(); np.testing.assert_allclose(daily.equity,d.equity,rtol=2e-6,atol=.5)

def tick_excursions(b,F,E):
    """Net episode MTM excursions on the exact frozen trade tape, not just decision marks.
    Uses first trade at each execution timestamp; day-end liquidation uses the last trade.
    Prior fees included, no hypothetical liquidation fee except actual exits.
    """
    from .data import raw_day,NS
    E=E.copy()
    if E.empty: return E
    E['mae_tick']=np.nan; E['mfe_tick']=np.nan
    for day,ep in E.groupby('day'):
        t,p,_,_=raw_day(b,day); f=F[F.day.eq(day)].sort_values('replay_row')
        times=pd.to_datetime(f.ts,utc=True).to_numpy(dtype='datetime64[ns]').astype('int64')
        ix=np.searchsorted(t,times,side='left')
        from src.tradeflow import session_clock as clock
        ix=np.where(f.action.eq('day_end'),clock.plan(day,t,p).index,ix)
        np.testing.assert_array_equal(t[ix],times)
        np.testing.assert_allclose(p[ix],f.price,rtol=1e-7,atol=1e-7)
        f=f.assign(tick_i=ix)
        for k,r in ep.iterrows():
            v=f[f.replay_row.between(r.entry_row,r.exit_row)].reset_index(drop=True); assert len(v)>=2
            lo=min(0.,r.net); hi=max(0.,r.net)
            for i in range(len(v)-1):
                a,c=v.iloc[i],v.iloc[i+1]; path=p[int(a.tick_i):int(c.tick_i)+1]
                assert len(path)>0
                mark1=a.equity+a.qty_after*(path.min()-a.price)-r.initial_equity
                mark2=a.equity+a.qty_after*(path.max()-a.price)-r.initial_equity
                lo=min(lo,mark1,mark2); hi=max(hi,mark1,mark2)
            E.loc[k,['mae_tick','mfe_tick']]=lo,hi
    return E
