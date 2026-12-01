import numpy as np
from sklearn.model_selection import GroupKFold


class PatientFolds:
    def __init__(self, patients, folds):
        self.patients = np.asarray(patients)
        if len(np.unique(self.patients)) < folds or folds < 2:
            raise ValueError('Insufficient independent groups')
        self.folds = folds

    def __iter__(self):
        for train,test in GroupKFold(self.folds).split(np.zeros(len(self.patients)),groups=self.patients):
            assert not set(self.patients[train]) & set(self.patients[test])
            yield train,test


def pearson(y,p):
    if len(y)<3 or np.ptp(y)==0 or np.ptp(p)==0:
        return float('nan')
    return float(np.corrcoef(y,p)[0,1])


def score_samples(y, draws):
    """Marginal empirical CRPS and joint energy score using exact finite ensemble sums."""
    if draws.ndim != y.ndim+1 or draws.shape[1:]!=y.shape or len(draws)<2:
        raise ValueError('Expected [draw, row, dimension] predictions')
    if not np.isfinite(y).all() or not np.isfinite(draws).all():
        raise ValueError('Nonfinite evaluation data')
    d=len(draws)
    ordered=np.sort(draws,axis=0)
    weights=(2*np.arange(1,d+1)-d-1).reshape((d,)+(1,)*y.ndim)
    crps=np.abs(draws-y).mean(0)-(weights*ordered).sum(0)/(d*d)
    flat=draws.reshape(d,len(y),-1); target=y.reshape(len(y),-1)
    energy=np.linalg.norm(flat-target,axis=-1).mean(0)
    pair=np.zeros(len(y))
    for i in range(d):
        pair+=np.linalg.norm(flat[i+1:]-flat[i],axis=-1).sum(0)
    energy-=pair/(d*d)
    return crps,energy


def patient_metrics(y, draws, patients, names, scales):
    point=np.median(draws,axis=0); crps,energy=score_samples(y,draws)
    lo,hi=np.quantile(draws,[.05,.95],axis=0)
    rows=[]
    for p in np.unique(patients):
        idx=np.asarray(patients)==p
        for s,r in enumerate(scales):
            for k,n in enumerate(names):
                a,b=y[idx,s,k],point[idx,s,k]
                rows.append(dict(patient=str(p),radius_um=r,program=n,n=int(idx.sum()),mae=float(np.mean(np.abs(a-b))),pearson=pearson(a,b),crps=float(crps[idx,s,k].mean()),coverage90=float(np.mean((a>=lo[idx,s,k])&(a<=hi[idx,s,k]))),interval_width=float(np.mean(hi[idx,s,k]-lo[idx,s,k])),energy_joint=float(energy[idx].mean())))
    return rows
