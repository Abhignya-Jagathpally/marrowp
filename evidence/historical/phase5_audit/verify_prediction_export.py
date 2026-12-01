#!/usr/bin/env python3
"""Recompute Phase 5 metrics locally from intact OOF predictions; no training."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CORE = {'median', 'geometry', 'local', 'neighbors', 'joint'}
KEY = ['patient', 'slide', 'scale_um', 'grid_x', 'grid_y', 'endpoint']
PKEY = ['patient', 'scale_um', 'endpoint', 'variant']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(run):
    run = Path(run)
    path = run / 'oof_predictions.csv.gz'
    expected = (run / 'prediction.sha256').read_text().split()[0]
    observed = digest(path)
    if observed != expected:
        raise ValueError(f'{path}: SHA256 mismatch ({observed} != {expected})')
    print(f'[integrity] {path.name}: {path.stat().st_size} bytes; SHA256 verified', flush=True)
    d = pd.read_csv(path, compression='gzip')  # full read also verifies gzip CRC/end marker
    if d.duplicated(KEY[1:]+['variant']).any():
        raise ValueError('Duplicate slide-region-endpoint-variant keys')
    if not set(CORE) <= set(d.variant):
        raise ValueError('Missing core variants')
    if d[KEY+['variant','fold']].isna().any().any():
        raise ValueError('Missing keys')
    if np.isinf(d[['actual','predicted']]).any().any():
        raise ValueError('Infinite value')
    fold_map = {}
    for f in json.loads((run/'folds.json').read_text()):
        if set(f['fit']) & set(f['test']):
            raise ValueError('Within-fold train/test overlap')
        for patient in f['test']:
            if patient in fold_map:
                raise ValueError('Patient tested twice')
            fold_map[patient] = f['fold']
    if not d.patient.map(fold_map).eq(d.fold).all():
        raise ValueError('Prediction fold assignment mismatch')
    base = d[d.variant.isin(CORE)].dropna(subset=['actual','predicted'])
    support = base.groupby(KEY).variant.nunique().reset_index(name='n')
    support = support[support.n == len(CORE)][KEY]
    scored = d.merge(support, on=KEY, how='inner').dropna(subset=['actual','predicted'])
    if scored.groupby(KEY).actual.nunique().max() != 1:
        raise ValueError('Different observed targets across variants')
    if any(len(g) != len(support) for _,g in scored.groupby('variant')) or set(scored.variant) != set(d.variant):
        raise ValueError('Unequal scored support (Phase 5 unadjusted runs only)')
    scored['error'] = (scored.actual-scored.predicted).abs()
    metrics = scored.groupby(PKEY).agg(mae=('error','mean'),n=('error','size')).reset_index()
    saved = pd.read_csv(run/'oof_patient_metrics.csv')
    m = saved.merge(metrics,on=PKEY,validate='one_to_one',suffixes=('_saved','_recomputed'))
    if len(m)!=len(saved) or len(m)!=len(metrics) or not m.n_saved.eq(m.n_recomputed).all() or not np.allclose(m.mae_saved,m.mae_recomputed,atol=1e-10,rtol=1e-10):
        raise ValueError('Patient metric mismatch')
    print(f'[MAE] {len(d)} predictions -> {len(support)} common regions across endpoints -> {len(m)} matching patient metrics',flush=True)
    ranks=[]
    for key,g in scored.groupby(['patient','slide','scale_um','endpoint','variant']):
        a,b=g.actual.to_numpy(),g.predicted.to_numpy()
        rho=float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
        ranks.append((*key,rho))
    r=pd.DataFrame(ranks,columns=['patient','slide','scale_um','endpoint','variant','spearman'])
    r=r.groupby(PKEY).spearman.mean().reset_index()
    saved_r=pd.read_csv(run/'oof_spatial_patient_metrics.csv')
    z=saved_r.merge(r,on=PKEY,validate='one_to_one',suffixes=('_saved','_recomputed'))
    if len(z)!=len(saved_r) or len(z)!=len(r) or not np.allclose(z.spearman_saved,z.spearman_recomputed,atol=1e-10,rtol=1e-10,equal_nan=True):
        raise ValueError('Spatial rank metric mismatch')
    print(f'[rank] {len(z)} matching patient rank metrics',flush=True)
    return dict(run=str(run),prediction_sha256=observed,bytes=path.stat().st_size,rows=len(d),common_support=len(support),patient_metric_rows=len(m),rank_metric_rows=len(z),patients=int(d.patient.nunique()),variants=sorted(d.variant.unique()),max_mae_difference=float(abs(m.mae_saved-m.mae_recomputed).max()),status='locally_recomputed_and_verified; not independent external validation')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('runs',nargs='+'); p.add_argument('--out',required=True); a=p.parse_args()
    results=[verify(r) for r in a.runs]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(results,indent=2)+'\n');print(f'[export] {out}: {out.stat().st_size} bytes',flush=True)
