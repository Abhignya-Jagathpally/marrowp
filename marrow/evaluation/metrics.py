import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from marrow.biology.programs import proportions
from marrow.common import log


def measured(t, registry):
    prop, eligible = proportions(t.counts)
    return registry.endpoints(prop, t.graph, eligible)


def evaluate(t, registry, predicted, variant, fold):
    actual, names = measured(t, registry)
    # Predict on exactly the image-eligible support used at deployment. Measured targets
    # use observed nonzero RNA counts only; the difference is explicit in the estimand.
    estimated, _ = registry.endpoints(predicted, t.graph, np.ones(len(predicted), dtype=bool))
    return records(t, names, actual, estimated, variant, fold)


def records(t, names, actual, estimated, variant, fold):
    frames = []
    for k, name in enumerate(names):
        frames.append(pd.DataFrame(dict(patient=t.patient, slide=t.slide, cell_id=t.ids, endpoint=name,
                                        variant=variant, fold=fold, actual=actual[:, k], predicted=estimated[:, k],
                                        cell_type=t.cell_types if t.cell_types is not None else 'unannotated')))
    return pd.concat(frames, ignore_index=True)


def weighted_medians(tissues, registry):
    values, weights = [], []
    from collections import Counter
    sizes = Counter()
    arrays = []
    for t in tissues:
        y, names = measured(t, registry)
        arrays.append(y)
        # endpoint-specific equal patient weights below
    for k in range(len(names)):
        sizes = Counter()
        for t,y in zip(tissues,arrays):
            sizes[t.patient] += np.isfinite(y[:, k]).sum()
        v, w = [], []
        for t,y in zip(tissues,arrays):
            valid = y[np.isfinite(y[:,k]),k]
            if len(valid):
                v.extend(valid); w.extend([1/sizes[t.patient]]*len(valid))
        if not v:
            values.append(np.nan); continue
        order = np.argsort(v); v, w = np.array(v)[order], np.array(w)[order]
        values.append(v[np.searchsorted(np.cumsum(w), np.sum(w)/2)])
    return np.asarray(values)


def patient_metrics(frame):
    rows = []
    for (p, endpoint, variant), df in frame.groupby(['patient','endpoint','variant'], sort=False):
        df = df.dropna(subset=['actual','predicted'])
        if df.empty:
            continue
        y, pred = df.actual.to_numpy(), df.predicted.to_numpy()
        corr = spearmanr(y, pred).statistic if len(y)>2 and np.ptp(y)>0 and np.ptp(pred)>0 else np.nan
        rows.append(dict(patient=p, endpoint=endpoint, variant=variant, n=len(y), mae=np.abs(y-pred).mean(), spearman=corr))
    return pd.DataFrame(rows)


def recoverability(metrics, cfg):
    rows = []
    rng = np.random.default_rng(cfg['seed'])
    for endpoint, group in metrics.groupby('endpoint'):
        p = group.pivot(index='patient', columns='variant', values='mae')
        if not {'geometry','local','neighbors','joint_mean'} <= set(p):
            continue
        p = p.dropna(subset=['geometry','local','neighbors','joint_mean'])
        if len(p)<2: continue
        m = .5*(p.geometry-p.local+p.neighbors-p.joint_mean)
        n = .5*(p.geometry-p.neighbors+p.local-p.joint_mean)
        for name, d in [('local_shapley',m),('neighbor_shapley',n),('total_gain',m+n)]:
            values = d.to_numpy()
            draws = rng.choice(values,(cfg['evaluation']['bootstrap'],len(values)),replace=True).mean(1)
            lo, hi = np.quantile(draws,[.025,.975])
            rows.append(dict(endpoint=endpoint, contrast=name, patients=len(values), gain=values.mean(), low=lo, high=hi,
                             interval_type='descriptive_patient_bootstrap'))
        for a,b in [('median','joint_attention'),('ridge_endpoint','joint_attention'),('boosted_endpoint','joint_attention'),('joint_mean','joint_attention'),('universal','joint_attention'),('geometry','local'),('local','joint_mean'),('composition','composition_local'),('composition_local','composition_joint')]:
            if a not in p or b not in p: continue
            v=(p[a]-p[b]).dropna().to_numpy()
            if len(v)<2: continue
            lo,hi=np.quantile(rng.choice(v,(cfg['evaluation']['bootstrap'],len(v)),replace=True).mean(1),[.025,.975])
            rows.append(dict(endpoint=endpoint,contrast=f'{a}_minus_{b}',patients=len(v),gain=v.mean(),low=lo,high=hi,interval_type='descriptive_patient_bootstrap'))
    return pd.DataFrame(rows)


def reliability(t, registry, seed):
    rng = np.random.default_rng(seed)
    a = rng.binomial(t.counts.astype(np.int64), .5)
    b = t.counts-a
    pa, va = proportions(a); pb, vb = proportions(b)
    eligible = va & vb
    ya,names = registry.endpoints(pa,t.graph,eligible); yb,_ = registry.endpoints(pb,t.graph,eligible)
    rows = []
    for k,name in enumerate(names):
        ok = np.isfinite(ya[:,k]) & np.isfinite(yb[:,k])
        x,y = ya[ok,k],yb[ok,k]
        r = spearmanr(x,y).statistic if len(x)>2 and np.ptp(x)>0 and np.ptp(y)>0 else np.nan
        rows.append(dict(patient=t.patient,slide=t.slide,endpoint=name,n=len(x),split_half_spearman=r))
    log(f'[reliability] {t.slide}: common nonzero split cells={eligible.sum()}/{len(eligible)}')
    return pd.DataFrame(rows)
