"""Audit exported author annotations against the unchanged human manifest. No label inference."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd


def audit(manifest, labels, out, tolerance_um=0.01):
    manifest, labels, out = map(Path, (manifest, labels, out))
    rows=json.loads(manifest.read_text())
    ids=[r['slide'] for r in rows]
    if len(ids)!=10 or set(ids)!={f'GSM{i}' for i in range(9035029,9035039)}:
        raise ValueError('Expected the ten original NDMM slides exactly once')
    lab=pd.read_csv(labels,dtype={'slide':str,'cell_id':str,'cell_type':str})
    required=['slide','cell_id','cell_type','source_x','source_y']
    if not set(required)<=set(lab.columns) or lab[required].isna().any().any() or lab.duplicated(['slide','cell_id']).any():
        raise ValueError('Missing or duplicated source annotation fields')
    if set(lab.slide)!=set(ids) or any(lab[k].str.strip().eq('').any() for k in required[:3]):
        raise ValueError('Incorrect slide mapping or empty label')
    if not np.isfinite(lab[['source_x','source_y']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite source coordinates')
    reports=[]
    for r in rows:
        s=r['slide']; p=manifest.parent/r['cells']; p=p.resolve()
        c=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p,dtype={'cell_id':str})
        c=c[['cell_id','x_centroid','y_centroid']].copy()
        if c.cell_id.isna().any() or c.cell_id.duplicated().any(): raise ValueError(f'{s}: invalid raw barcodes')
        if not np.isfinite(c[['x_centroid','y_centroid']].to_numpy(dtype=float)).all(): raise ValueError(f'{s}: invalid raw coordinates')
        c.cell_id=c.cell_id.astype(str)
        a=lab[lab.slide==s]; j=c.merge(a,on='cell_id',how='inner',validate='one_to_one')
        if len(j)!=len(a): raise ValueError(f'{s}: {len(a)-len(j)} author labels absent from raw coordinate file; do not guess barcode transformations')
        d=np.hypot(j.x_centroid-j.source_x,j.y_centroid-j.source_y)
        if not len(d) or d.max()>tolerance_um: raise ValueError(f'{s}: centroid mismatch; review raw coordinate units/source')
        rec=dict(slide=s,raw_cells=len(c),labeled_cells=len(j),unknown_cells=len(c)-len(j),coverage=len(j)/len(c),max_coordinate_error_um=float(d.max()),passes_previous_80pct=bool(len(j)/len(c)>=.8))
        reports.append(rec); print('[coverage]',json.dumps(rec),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(reports).to_csv(out/'coverage.csv',index=False)
    lab.groupby(['slide','cell_type']).size().rename('n').reset_index().to_csv(out/'label_counts.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),tolerance_um=tolerance_um,all_pass_previous_80pct=all(x['passes_previous_80pct'] for x in reports),interpretation='RNA-derived QC-selected labels; audit only, not approval or causal adjustment'),indent=2)+'\n')
    print('[export] coverage.csv, label_counts.csv, audit.json; no training or automatic review',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--labels',required=True); p.add_argument('--out',required=True); a=p.parse_args(); audit(a.manifest,a.labels,a.out)
