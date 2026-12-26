"""Load only trusted local compact exports. Never fit a model in the terminal."""
from src.tradeflow import session_clock as clock
from pathlib import Path
import hashlib, json, pickle
import numpy as np
import pandas as pd
from .features import ORDER, CLUSTER_COLS

def discover(root):
    root=Path(root); return {p.parent.name:p for p in sorted(root.glob('*/*_strategy.json')) if p.name==p.parent.name+'_strategy.json' and (p.parent/(p.parent.name+'_model.pkl')).is_file()}

class Bundle:
    def __init__(self,path,*,offline=False):
        path=Path(path); m=json.loads(path.read_text(encoding='utf-8')); self.meta=m
        clock.require(m,path)
        if m.get('historical_cutoff') != clock.setting() or (not offline and m.get('required_live_cutoff') != clock.setting()):
            raise ValueError('Время выхода в исследовании и исполнении не совпадает')
        identity_ok = path.name==m['ticker']+'_strategy.json' if offline else m['ticker']==path.parent.name
        if m['schema_version']!=1 or not identity_ok or m['decision_step_seconds']!=5 or m['timezone']!='Europe/Moscow': raise ValueError('Unsupported bundle contract')
        p=m['preprocessing']; self.w=int(m['window_trades']); self.h=float(m['horizon_seconds'])
        if p['base_window']!=25 or p['history_days']!=5 or p['ewma_halflife_seconds']!=60 or p['cluster_cols']!=CLUSTER_COLS: raise ValueError('Unsupported preprocessing')
        self.names=ORDER+CLUSTER_COLS+[f'kmeans_{k}' for k in p['k_values']]+[f'dbscan_{k}' for k in p['db_values']]
        if m['feature_order']!=self.names or m['class_ids']!=[0,1,2]: raise ValueError('Feature/class mismatch')
        if Path(m['model_file']).name!=m['model_file']: raise ValueError('Invalid model path')
        raw=(path.parent/m['model_file']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=m['model_sha256']: raise ValueError('Model hash mismatch')
        import sklearn, catboost
        for k,v in [('sklearn',sklearn.__version__),('catboost',catboost.__version__),('numpy',np.__version__),('pandas',pd.__version__)]:
            if v!=m['versions'][k]: raise RuntimeError(f'{k}: installed {v}, export requires {m["versions"][k]}')
        # Pickle is executable: only the owner's trusted, verified local exports.
        self.obj=pickle.loads(raw); o=self.obj
        for k,expected in [('feature_order',self.names),('cluster_cols',CLUSTER_COLS),('k_values',p['k_values']),('db_values',p['db_values'])]:
            if list(o[k])!=expected: raise ValueError(f'Export mismatch {k}')
        if list(o['classifier'].classes_)!=[0,1,2]: raise ValueError('CatBoost classes mismatch')
        for k in ['classifier','regressor']:
            if len(o[k].feature_names_)!=len(self.names): raise ValueError('CatBoost dimension mismatch')
    def predict(self,f,regime):
        o=self.obj; x=pd.DataFrame([regime],columns=CLUSTER_COLS,dtype='float32').replace([np.inf,-np.inf],np.nan).fillna(o['median'])
        a=o['scaler'].transform(x).astype('float32'); k=int(o['kmeans'].predict(a)[0]); db=-1
        if o['dbscan_nearest_core'] is not None:
            d,i=o['dbscan_nearest_core'].kneighbors(a); b=o['dbscan']; db=int(b.labels_[b.core_sample_indices_[i[0,0]]]) if d[0,0]<=b.eps else -1
        mat=np.ascontiguousarray([list(f[ORDER])+list(regime)+[k==v for v in o['k_values']]+[db==v for v in o['db_values']]],dtype=np.float32)
        pp=o['classifier'].predict_proba(mat,thread_count=1)[0]; mu=float(o['regressor'].predict(mat,thread_count=1)[0])
        if not np.isfinite(pp).all() or not np.isfinite(mu) or not np.isclose(pp.sum(),1): raise ValueError('Invalid forecast')
        return pp,mu,mat,k,db
