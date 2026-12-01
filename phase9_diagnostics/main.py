"""Audit frozen Phase 9C OOF predictions. No training, RNA, images or annotation."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEY=['patient','slide','fold','grid_x','grid_y','endpoint']
VAR=['median','image_signal','image_texture','image_embedding','image_context','assay_geometry','assay_geometry_texture','assay_geometry_embedding']
OFFSETS=[(4,0),(-4,0),(0,4),(0,-4),(8,0),(-8,0),(0,8),(0,-8)]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def rho(a,b):
    return float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan

def wide_table(frame):
    required=set(KEY+['variant','actual','depth','predicted'])
    if not required<=set(frame) or frame[KEY+['variant']].isna().any().any() or frame.duplicated(KEY+['variant']).any(): raise ValueError('invalid prediction keys')
    if set(frame.variant)!=set(VAR): raise ValueError('variant set differs')
    if not np.isfinite(frame.predicted).all() or not np.isfinite(frame.depth).all() or (frame.depth<0).any(): raise ValueError('invalid prediction/depth')
    if not ((frame.depth==0)==frame.actual.isna()).all() or not np.isfinite(frame.actual.dropna()).all(): raise ValueError('invalid molecular support')
    g=frame.groupby(KEY,sort=False,dropna=False)
    if not g.size().eq(len(VAR)).all() or not g.actual.nunique(dropna=False).eq(1).all() or not g.depth.nunique(dropna=False).eq(1).all(): raise ValueError('nonidentical model support or target')
    base=g[['actual','depth']].first()
    w=base.join(frame.pivot(index=KEY,columns='variant',values='predicted')).reset_index()
    if w[VAR].isna().any().any(): raise ValueError('missing predictions')
    return w

def verify_folds(w,audit):
    seen=set(); groups=set(w.patient)
    for f in audit['folds']:
        tr,te=set(f['train']),set(f['test'])
        if tr&te or seen&te or tr|te!=groups: raise ValueError('fold overlap or incompleteness')
        if set(w.loc[w.fold==f['fold'],'patient'])!=te: raise ValueError('fold assignment mismatch')
        seen|=te
    if seen!=groups or w.fold.nunique()!=len(audit['folds']): raise ValueError('fold coverage mismatch')

def diagnostics(w):
    metrics=[]; spatial=[]
    for (patient,endpoint), pg in w.groupby(['patient','endpoint']):
        p=pg[pg.depth>0]; y=p.actual.to_numpy()
        if not len(y): raise ValueError('empty measured group')
        for v in VAR:
            z=p[v].to_numpy(); dy=y-np.median(y); dz=z-np.median(z)
            metrics.append(dict(patient=patient,endpoint=endpoint,variant=v,n=len(y),mae=np.abs(y-z).mean(),spearman=rho(y,z),actual_median=np.median(y),prediction_median=np.median(z),median_residual=np.median(z-y),centered_mae=np.abs(dy-dz).mean(),oracle_median_mae=np.abs(dy).mean(),centered_gain=np.abs(dy).mean()-np.abs(dy-dz).mean(),actual_iqr=np.quantile(y,.75)-np.quantile(y,.25),predicted_iqr=np.quantile(z,.75)-np.quantile(z,.25)))
        # compare spatially aligned and displaced predictions on identical measured target tiles.
        for slide,s in p.groupby('slide'):
            for dx,dy in OFFSETS:
                target=s.copy(); donor=s[['grid_x','grid_y']+VAR].copy(); donor.grid_x-=dx; donor.grid_y-=dy
                both=target.merge(donor,on=['grid_x','grid_y'],suffixes=('','_shift'),validate='one_to_one')
                for v in VAR:
                    y=both.actual.to_numpy(); z=both[v].to_numpy(); t=both[v+'_shift'].to_numpy()
                    spatial.append(dict(patient=patient,slide=slide,endpoint=endpoint,variant=v,dx=dx,dy=dy,n=len(both),aligned_rho=rho(y,z) if len(y)>=30 else np.nan,shifted_rho=rho(y,t) if len(y)>=30 else np.nan,aligned_mae=np.abs(y-z).mean() if len(y)>=30 else np.nan,shifted_mae=np.abs(y-t).mean() if len(y)>=30 else np.nan))
    return pd.DataFrame(metrics),pd.DataFrame(spatial)

def compare_metrics(m,old):
    keys=['patient','endpoint','variant']; cols=['n','mae','spearman']; a=m[keys+cols].sort_values(keys).reset_index(drop=True); b=old[keys+cols].sort_values(keys).reset_index(drop=True)
    if not a[keys].equals(b[keys]) or not np.allclose(a[cols],b[cols],rtol=1e-9,atol=1e-10,equal_nan=True): raise ValueError('submitted metrics do not reproduce')
    return {c:float(np.nanmax(np.abs(a[c]-b[c]))) for c in cols}

def run(root,out):
    root=Path(root); out=Path(out); audit=json.loads((root/'audit.json').read_text()); p=root/'oof_predictions.csv.gz'; actual=sha(p)
    if actual!=audit['predictions_sha256']: raise ValueError('original prediction SHA256 mismatch; use intact server export')
    f=pd.read_csv(p); print('[read]',f.shape,'sha256',actual,flush=True); w=wide_table(f); verify_folds(w,audit)
    expected={(x['slide'],x['patient']):(x['eligible'],x['measured']) for x in audit['provenance']}
    endpoints=set(audit['config']['endpoints']);
    if set(w.endpoint)!=endpoints or set(map(tuple,w[['slide','patient']].drop_duplicates().values))!=set(expected): raise ValueError('provenance mismatch')
    for (s,patient,ep),g in w.groupby(['slide','patient','endpoint']):
        if (len(g),int((g.depth>0).sum()))!=expected[(s,patient)]: raise ValueError('support count mismatch')
    # identical target-region coordinates and depth across endpoints
    if not w.groupby(['slide','grid_x','grid_y']).endpoint.nunique().eq(len(endpoints)).all() or not w.groupby(['slide','grid_x','grid_y']).depth.nunique().eq(1).all(): raise ValueError('endpoint support differs')
    m,d=diagnostics(w); errors=compare_metrics(m,pd.read_csv(root/'patient_metrics.csv')); print('[verify]',len(m),'metric records',errors,flush=True)
    out.mkdir(parents=True,exist_ok=False); m.to_csv(out/'diagnostics.csv',index=False); d.to_csv(out/'spatial_displacements.csv',index=False)
    summary=m.groupby(['endpoint','variant']).agg(patients=('patient','nunique'),mean_mae=('mae','mean'),median_rho=('spearman','median'),mean_centered_mae=('centered_mae','mean'),mean_centered_gain=('centered_gain','mean'),median_bias=('median_residual','median'),median_actual_iqr=('actual_iqr','median'),median_prediction_iqr=('predicted_iqr','median')).reset_index(); summary.to_csv(out/'summary.csv',index=False)
    d['rho_gain']=d.aligned_rho-d.shifted_rho; d['mae_gain']=d.shifted_mae-d.aligned_mae
    ds=d.groupby(['patient','endpoint','variant']).agg(valid_offsets=('rho_gain','count'),median_rho_gain=('rho_gain','median'),median_mae_gain=('mae_gain','median')).reset_index(); ds.to_csv(out/'displacement_summary.csv',index=False)
    chunks=out/'compact_predictions'; chunks.mkdir(); manifest=[]
    for i,((slide,ep),g) in enumerate(w.groupby(['slide','endpoint'],sort=True)):
        path=chunks/f'{i:03d}.csv.gz'; g.to_csv(path,index=False,compression={'method':'gzip','mtime':0}); manifest.append(dict(file=str(path.relative_to(out)),sha256=sha(path),rows=len(g),bytes=path.stat().st_size,slide=slide,endpoint=ep))
    # verify compact exports before delivery
    reread=pd.concat([pd.read_csv(out/x['file']) for x in manifest],ignore_index=True).sort_values(KEY).reset_index(drop=True); orig=w.sort_values(KEY).reset_index(drop=True)
    if not reread[KEY].equals(orig[KEY]) or not np.allclose(reread[['actual','depth']+VAR],orig[['actual','depth']+VAR],rtol=1e-12,atol=1e-12,equal_nan=True): raise ValueError('compact round-trip failed')
    files=[dict(file=x.name,sha256=sha(x),bytes=x.stat().st_size) for x in sorted(out.glob('*.csv'))]; (out/'verification.json').write_text(json.dumps(dict(source_sha256=actual,source_rows=len(f),wide_rows=len(w),measured_rows=int((w.depth>0).sum()),metric_max_errors=errors,chunks=manifest,files=files,claim='exploratory frozen predictions; median-centering uses observed targets solely for evaluation; spatial displacements are descriptive matched-support controls, not randomization tests'),indent=2)); print('[complete]',len(w),'wide rows',len(manifest),'compact chunks',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--run',required=True); a.add_argument('--out',required=True); args=a.parse_args(); run(args.run,args.out)
