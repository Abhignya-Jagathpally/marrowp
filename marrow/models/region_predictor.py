"""Patient-balanced, training-only tuning of nested information views."""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from marrow.common import log


def weights(groups):
    _,inverse,n=np.unique(groups,return_inverse=True,return_counts=True)
    w=1./n[inverse]; return w/w.mean()


def weighted_median(y,w):
    order=np.argsort(y); return float(y[order][np.searchsorted(np.cumsum(w[order]),w.sum()/2)])


# All nonlinear variants use the same estimator, loss and tuning budget.
BOOSTED_VIEWS = {
    'boosted': 'joint',
    'boosted_geometry': 'geometry',
    'boosted_local': 'local',
    'boosted_neighbors': 'neighbors',
    'boosted_shifted': 'shifted',
    'boosted_composition': 'composition',
    'boosted_composition_local': 'composition_local',
    'boosted_composition_joint': 'composition_joint',
    'boosted_nuclear': 'nuclear',
    'boosted_local_nuclear': 'local_nuclear',
    'boosted_composition_local_nuclear': 'composition_local_nuclear',
    'boosted_composition_availability': 'composition_availability',
    'boosted_composition_availability_local': 'composition_availability_local',
    'boosted_composition_availability_local_nuclear': 'composition_availability_local_nuclear',
}


def information_view(variant):
    return BOOSTED_VIEWS.get(variant,variant)


def views(region,variant):
    variant=information_view(variant)
    x=[region.geometry]
    if variant.startswith('composition'):
        if region.composition is None: raise ValueError('Measured composition missing')
        if variant.startswith("composition_availability"):
            a=getattr(region,"annotation_availability",None)
            if a is None: raise ValueError("Annotation availability missing")
            x.append(a)
        else: x.append(region.composition)
    if variant in ('local','joint','boosted','composition_local','composition_joint','local_nuclear','composition_local_nuclear','composition_availability_local','composition_availability_local_nuclear'): x.append(region.local)
    if variant in ('nuclear','local_nuclear','composition_local_nuclear','composition_availability_local_nuclear'):
        if getattr(region,'nuclear',None) is None: raise ValueError('Nuclear patch features missing')
        x.append(region.nuclear)
    if variant in ('neighbors','joint','boosted','composition_joint'): x.append(region.context)
    if variant=='shifted':
        # Displace the image field in ordered tile space; not a valid exact permutation test.
        shift=max(1,len(region.grid)//3); x.extend([np.roll(region.local,shift,axis=0),np.roll(region.context,shift,axis=0)])
    return np.column_stack(x)


@dataclass
class FittedEndpoint:
    variant: str
    scaler: object
    estimator: object
    constant: float | None
    nonnegative: bool

    def predict(self,x):
        y=np.full(len(x),self.constant) if self.constant is not None else self.estimator.predict(self.scaler.transform(x))
        return np.maximum(y,0) if self.nonnegative else y


class RegionPredictor:
    def __init__(self, settings, seed):
        self.cfg,self.seed=settings,seed

    def fit_once(self,x,y,g,variant,alpha,nonnegative):
        w=weights(g)
        if variant=='median': return FittedEndpoint(variant,None,None,weighted_median(y,w),nonnegative)
        scaler=StandardScaler().fit(x,sample_weight=w)
        if variant in BOOSTED_VIEWS: model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=80,max_leaf_nodes=7,l2_regularization=alpha,random_state=self.seed,early_stopping=False)
        else: model=Ridge(alpha=alpha)
        model.fit(scaler.transform(x),y,sample_weight=w)
        return FittedEndpoint(variant,scaler,model,None,nonnegative)

    def fit(self,x,y,groups,variant,nonnegative):
        ok=np.isfinite(y); x,y,groups=x[ok],y[ok],groups[ok]
        n=len(np.unique(groups))
        if n<3: raise ValueError('At least three measured training patients required per endpoint')
        candidates=self.cfg['ridge_alphas'] if variant!='median' else [0.]
        if variant in BOOSTED_VIEWS: candidates=self.cfg.get('boosted_l2',[1.,10.])
        cv=GroupKFold(n_splits=min(3,n)); risks=[]
        for alpha in candidates:
            errors=[]
            for tr,te in cv.split(x,y,groups):
                fit=self.fit_once(x[tr],y[tr],groups[tr],variant,alpha,nonnegative)
                residual=np.abs(y[te]-fit.predict(x[te]))
                errors.extend([residual[groups[te]==p].mean() for p in np.unique(groups[te])])
            risks.append(float(np.mean(errors)))
        best=int(np.argmin(risks)); log(f'[region_fit] {variant}: rows={len(x)}, features={x.shape[1]}, patients={n}, alpha={candidates[best]}, inner_patient_MAE={risks[best]:.5g}')
        return self.fit_once(x,y,groups,variant,candidates[best],nonnegative)
