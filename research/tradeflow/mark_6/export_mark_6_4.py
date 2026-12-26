"""Compact Mark 6.4 export: exactly two output files, no CatBoost retraining.
Run export_bundle(globals()) after the final notebook cell. Research only.
"""
from src.tradeflow import session_clock as clock
from pathlib import Path
import hashlib, json, pickle, platform
import numpy as np
import pandas as pd
import catboost, sklearn
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

def export_bundle(ns):
    g=ns; out=Path(g['OUT']); m=json.loads((out/'manifest.json').read_text())
    clock.require(m,out)
    assert m['run_id']==g['key'] and m['ticker']==g['TICKER']
    selected=next((x for x in m['scales'] if x['trial']==m['selected_trial']),None)
    if selected is None: raise RuntimeError('FLAT selected: no active strategy to export')
    w,h=selected['window'],selected['h']; _,cp,rp,mp=g['model_paths'](w,h)
    clf=CatBoostClassifier(); clf.load_model(str(cp)); reg=CatBoostRegressor(); reg.load_model(str(rp))
    D=g['D']; cols=g['cluster_cols']; train=D.period.eq('train'); X=D[cols].replace([np.inf,-np.inf],np.nan); med=X[train].median().fillna(0); X=X.fillna(med)
    # Rebuild train-only preprocessing even when base.parquet was loaded from cache.
    with threadpool_limits(limits=g['THREADS']):
        sc=StandardScaler().fit(X[train]); A=sc.transform(X).astype('float32'); tr=A[train]; rng=np.random.default_rng(g['SEED']); sample=tr[rng.choice(len(tr),min(3000,len(tr)),replace=False)]
        km=KMeans(n_clusters=5,n_init=5,random_state=g['SEED']).fit(sample); db=DBSCAN(eps=1.5,min_samples=20).fit(sample); nn=None
        pred=np.full(len(A),-1,dtype=int)
        if len(db.core_sample_indices_):
            nn=NearestNeighbors(n_neighbors=1,n_jobs=g['THREADS']).fit(db.components_)
            for i in range(0,len(A),50000):
                dist,ix=nn.kneighbors(A[i:i+50000]); pred[i:i+50000]=np.where(dist[:,0]<=db.eps,db.labels_[db.core_sample_indices_[ix[:,0]]],-1)
    np.testing.assert_array_equal(km.predict(A),D.kmeans.to_numpy()); np.testing.assert_array_equal(pred,D.dbscan.to_numpy())
    names=['move','vol','tfi','count','activity','impact','delta','persistence','concentration']+list(cols)+[f'kmeans_{k}' for k in g['K_VALUES']]+[f'dbscan_{k}' for k in g['DB_VALUES']]
    ids=np.flatnonzero(D.period.eq('validation_a'))[:128]; z=g['scale_data'](w,h,ids); mat=g['matrix'](z,True); assert mat.shape[1]==len(names)
    f=pd.read_parquet(out/'local_forecasts.parquet'); f=f[f.window.eq(w)&f.h.eq(h)&f.period.eq('validation_a')].set_index('ts'); q=f.loc[D.loc[ids,'ts']]; np.testing.assert_allclose(clf.predict_proba(mat),q[['p_down','p_flat','p_up']],rtol=1e-6,atol=1e-7); np.testing.assert_allclose(reg.predict(mat),q.mu_bps,rtol=1e-6,atol=1e-7)
    dest=out/'export_compact'/m['run_id']; dest.mkdir(parents=True,exist_ok=True)
    model_file=dest/f"{m['ticker']}_model.pkl"
    strategy_file=dest/f"{m['ticker']}_strategy.json"
    package=dict(classifier=clf,regressor=reg,median=med,scaler=sc,kmeans=km,dbscan=db,dbscan_nearest_core=nn,feature_order=names,k_values=list(g['K_VALUES']),db_values=list(g['DB_VALUES']),cluster_cols=list(cols))
    meta=dict(schema_version=1,mark='6.4',legacy_mark='6.6',run_id=m['run_id'],ticker=m['ticker'],window_trades=w,horizon_seconds=h,policy=selected['mode'],policy_params=selected['params'],signal_scale=selected['scale'],feature_order=names,class_order=['down','flat','up'],class_ids=[int(x) for x in clf.classes_],label_bps=g['LABEL_BPS'],decision_step_seconds=g['STEP'],max_entry_wait_seconds=g['MAX_ENTRY_WAIT'],max_exit_wait_seconds=g['MAX_EXIT_WAIT'],research_roundtrip_bps=g['TUNE_COST'],timezone='Europe/Moscow',required_live_cutoff='23:00',historical_cutoff=clock.setting(),session_contract=clock.contract(),live_trading_approved=False,preprocessing=dict(base_window=25,history_days=5,ewma_halflife_seconds=60,cluster_cols=list(cols),k_values=[int(x) for x in g['K_VALUES']],db_values=[int(x) for x in g['DB_VALUES']],seed=g['SEED']),model_file=model_file.name,versions=dict(python=platform.python_version(),catboost=catboost.__version__,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),notes='Только для исторического сравнения. Предпоследняя сделка определяется задним числом. Для подачи заявок использовать нельзя.')
    # Serialize both files before publishing either. Existing legacy exports are untouched.
    payload=pickle.dumps(package,protocol=pickle.HIGHEST_PROTOCOL)
    restored=pickle.loads(payload)
    np.testing.assert_allclose(restored['classifier'].predict_proba(mat),clf.predict_proba(mat),rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(restored['regressor'].predict(mat),reg.predict(mat),rtol=1e-7,atol=1e-8)
    meta['model_sha256']=hashlib.sha256(payload).hexdigest()
    encoded=json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
    for path, data in [(model_file,payload),(strategy_file,encoded)]:
        tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_bytes(data); tmp.replace(path)
    print('Exported:',dest); return dest
