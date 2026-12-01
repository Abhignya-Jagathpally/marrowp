"""Fold-local compression and group-cross-fitted nuisance models."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


def balanced_weights(groups):
    _, inv, counts=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/counts[inv]
    return w/w.mean()


class StableScaler:
    """Weighted train-only scaling; mask numerically constant channels and bound features."""
    def __init__(self,clip=8.,floor=1e-4):
        self.clip=clip;self.floor=floor

    def fit(self,x,sample_weight=None):
        x=np.asarray(x,dtype=np.float64);self.mean_=np.average(x,axis=0,weights=sample_weight);sd=np.sqrt(np.average((x-self.mean_)**2,axis=0,weights=sample_weight));self.active=sd>=self.floor*np.maximum(1,np.abs(self.mean_));self.scale_=np.where(self.active,sd,1.)
        return self

    def transform(self,x):
        z=(np.asarray(x,dtype=np.float64)-self.mean_)/self.scale_;z[...,~self.active]=0
        if self.clip is not None:z=np.clip(z,-self.clip,self.clip)
        return z.astype('float32')

    def inverse_transform(self,z):
        return np.asarray(z)*self.scale_*self.active+self.mean_


class WeightedRidge:
    def __init__(self,alpha):
        self.alpha=alpha

    def fit(self,x,y,groups):
        w=balanced_weights(groups)
        self.scale=StableScaler().fit(x,sample_weight=w)
        self.reg=Ridge(alpha=self.alpha).fit(self.scale.transform(x),y,sample_weight=w)
        return self

    def predict(self,x):
        return self.reg.predict(self.scale.transform(x))


class CrossFit:
    """Nuisance predictions for training groups are out of group; test uses outer train only."""
    def __init__(self,alpha,folds):
        self.alpha=alpha;self.folds=folds

    def run(self,x,y,groups,tr,te):
        n=len(np.unique(groups[tr])); k=min(n,self.folds)
        if k<2 or set(groups[tr])&set(groups[te]):
            raise ValueError('Disjoint groups and at least two training groups required')
        oof=np.full((len(tr),y.shape[1]),np.nan,dtype=np.float32)
        for a,b in GroupKFold(k).split(x[tr],groups=groups[tr]):
            reg=WeightedRidge(self.alpha).fit(x[tr[a]],y[tr[a]],groups[tr[a]])
            oof[b]=reg.predict(x[tr[b]])
        if not np.isfinite(oof).all():raise ValueError('Incomplete nuisance cross-fitting')
        final=WeightedRidge(self.alpha).fit(x[tr],y[tr],groups[tr])
        return oof,final.predict(x[te]).astype('float32'),final


class FoldDesign:
    def __init__(self,cache,graphs,tr,components,seed):
        d=cache.data;n=len(cache.group);w=balanced_weights(cache.group[tr])
        self.views={};self.compressors=[]
        # PCA has no sample weights; the frozen pilot has equal anchors per slide.
        # No test image enters the PCA fit.
        fields=[]
        for s in range(3):
            z=d['embedding'][:,s]
            if z.shape[1]:
                scaler=StableScaler().fit(z[tr],sample_weight=w)
                pca=PCA(n_components=min(components,z.shape[1],len(tr)-1),svd_solver='randomized',random_state=seed).fit(scaler.transform(z[tr]))
                fields.append(pca.transform(scaler.transform(z)).astype('float32'))
                self.compressors.append((scaler,pca))
        image=np.concatenate([d['texture'].reshape(n,-1),*fields],axis=1)
        geometry=d['geometry'].reshape(n,-1)
        control=np.concatenate((geometry,d['composition'].reshape(n,-1)),axis=1)
        for name,x in [('image',image),('geometry',geometry),('control',control)]:
            # Standardization before diffusion makes bands numerically comparable.
            x=StableScaler().fit(x[tr],sample_weight=w).transform(x).astype('float32')
            self.views[name+'_local']=x
            for mode in ('wavelet','lowpass'):
                out=np.empty((n,4*x.shape[1]),dtype=np.float32)
                for sid,(ix,graph) in graphs.items():out[ix]=graph.features(x[ix],mode)
                self.views[name+'_'+mode]=out
