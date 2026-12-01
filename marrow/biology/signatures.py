from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marrow.common import log, write_json, digest


class DrugSignatureDiscovery:
    """One preprocessed, patient-level row per drug; response increases with resistance."""
    def __init__(self, seed):
        self.seed = seed

    def run(self, discovery, validation, universe, drug, out, synthetic=False):
        a, b = pd.read_csv(discovery), pd.read_csv(validation)
        genes = list(universe)
        for df in (a,b):
            if df.patient.duplicated().any() or len(df)<5 or set(df.drug) != {drug}:
                raise ValueError('Need unique patients, >=5 rows and exactly the requested drug in each cohort')
            if not np.isfinite(df[genes+['resistance']].to_numpy(float)).all():
                raise ValueError('Nonfinite response or expression')
        if set(a.patient) & set(b.patient):
            raise ValueError('Discovery and replication patients overlap')
        x,y = a[genes].to_numpy(float), a.resistance.to_numpy(float)
        if np.ptp(y)==0 or np.ptp(b.resistance)==0:
            raise ValueError('Constant response')
        log(f'[signature] discovery={x.shape}, replication={b[genes].shape}, drug={drug}')
        pipe = make_pipeline(StandardScaler(), ElasticNet(max_iter=20000))
        grid = {'elasticnet__alpha':[.001,.01,.1,1.], 'elasticnet__l1_ratio':[.25,.5,.9]}
        outer = KFold(min(5,len(a)),shuffle=True,random_state=self.seed)
        preds=np.empty(len(a)); weights=[]
        def search(x,y):
            return GridSearchCV(pipe,grid,scoring='neg_mean_absolute_error',cv=KFold(min(4,len(y)),shuffle=True,random_state=self.seed)).fit(x,y)
        for i,(tr,te) in enumerate(outer.split(x)):
            fit=search(x[tr],y[tr]); preds[te]=fit.predict(x[te]); model=fit.best_estimator_
            weights.append(model[-1].coef_/model[0].scale_)
            log(f'[signature] fold={i}, train={len(tr)}, heldout={len(te)}, selected={np.count_nonzero(weights[-1])}')
        fit=search(x,y); model=fit.best_estimator_
        coef=model[-1].coef_/model[0].scale_
        intercept=float(model[-1].intercept_ - model[0].mean_ @ coef)
        pred=fit.predict(b[genes].to_numpy(float))
        stability=np.mean(np.sign(weights)==np.sign(coef),axis=0)
        out=Path(out); out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(dict(gene=genes,weight=coef,fold_sign_agreement=stability)).to_csv(out/'weights.csv',index=False)
        pd.DataFrame(dict(patient=a.patient,actual=y,predicted=preds)).to_csv(out/'discovery_oof.csv',index=False)
        pd.DataFrame(dict(patient=b.patient,actual=b.resistance,predicted=pred)).to_csv(out/'replication.csv',index=False)
        def corr(y,p):
            return float(spearmanr(y,p).statistic) if np.ptp(p)>0 else None
        summary=dict(drug=drug,synthetic=bool(synthetic),universe=genes,discovery_patients=len(a),replication_patients=len(b),discovery_spearman=corr(y,preds),
                     replication_spearman=corr(b.resistance,pred),replication_mae=float(np.abs(b.resistance-pred).mean()),
                     intercept=intercept,selected=int(np.count_nonzero(coef)),discovery_sha256=digest(discovery),validation_sha256=digest(validation),
                     status='candidate_not_automatically_approved',transform='signed_log; input must already be log1p(1e4 * proportion) over identical universe')
        write_json(out/'summary.json',summary)
        write_json(out/'candidate_program.json',dict(weights={g:float(w) for g,w in zip(genes,coef) if w!=0},transform='signed_log',evidence=summary))
        log(f'[signature] {summary}')
