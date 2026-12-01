"""Independently reproduce reported metrics from small prediction shards."""
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from marrow.biology.screen.main import sha
from marrow.common import write_json, log
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.shells import ShellSimplex
from marrow.multiscale.human import NAMES,SCALES
from marrow.multiscale.validation import patient_metrics

class PredictionAudit:
    def __init__(self,run):self.run=Path(run)
    def run_audit(self,out,maps_model=None):
        out=Path(out);out.mkdir(parents=True,exist_ok=False);base=self.run/'predictions';index=json.loads((base/'index.json').read_text());groups=defaultdict(list)
        if len({r['file'] for r in index})!=len(index):raise ValueError('Duplicate shard paths')
        for r in index:groups[(r['fold'],r['model'],r['slide'])].append(r)
        ref=pd.read_csv(self.run/'specimen_metrics.csv'); keys=['fold','model','slide','radius_um','program']; observed=[];support={};max_count=0.;max_shell=0.;total=0
        if maps_model:(out/'maps').mkdir()
        for (fold,model,slide),records in groups.items():
            ids=[];xy=[];actual=[];draws=[]
            for r in sorted(records,key=lambda a:a['file']):
                path=base/r['file']
                if path.parent.resolve()!=base.resolve() or path.stat().st_size!=r['bytes'] or sha(path)!=r['sha256']:raise ValueError(f'Shard mismatch: {path}')
                with np.load(path,allow_pickle=False) as z:
                    a=z['actual'];cnt=z['counts'];d=cnt.sum(-1);pred=z['draws'];check=ProgramPanel.with_union(np.log1p(1e4*cnt[...,:5]/d[...,None]).astype('float32'))
                    max_count=max(max_count,float(np.max(abs(a-check))))
                    if not np.allclose(a,check,atol=1e-6,rtol=1e-6):raise ValueError('Observed target mismatch')
                    if len(a)!=r['rows'] or (pred<0).any() or not np.isfinite(pred).all():raise ValueError('Invalid prediction shard')
                    if 'shell_mass' in z:
                        mass=z['shell_mass'];expected=ShellSimplex.scores(torch.from_numpy(mass)).numpy();max_shell=max(max_shell,float(np.max(abs(pred-expected))))
                        if (mass<0).any() or not np.allclose(mass.sum((-1,-2)),1,atol=1e-6) or not np.allclose(pred,expected,atol=1e-6,rtol=1e-6):raise ValueError('Shell coherence failure')
                    ids.append(z['ids']);xy.append(z['xy']);actual.append(a);draws.append(pred)
            ids=np.concatenate(ids);xy=np.concatenate(xy);actual=np.concatenate(actual);draws=ProgramPanel.with_union(np.concatenate(draws,axis=1));total+=len(ids)
            if len(set(ids))!=len(ids):raise ValueError('Duplicate IDs')
            if slide in support and (not np.array_equal(ids,support[slide][0]) or not np.array_equal(actual,support[slide][1])):raise ValueError('Model support differs')
            support[slide]=(ids,actual)
            for r in patient_metrics(actual,draws,np.repeat(slide,len(ids)),NAMES,SCALES):
                r['slide']=r.pop('patient');observed.append(dict(fold=fold,model=model,**r))
            if model==maps_model:
                point=np.median(draws,axis=0);lo,hi=np.quantile(draws,[.05,.95],axis=0);rows=[]
                for s,rad in enumerate(SCALES):
                    for k,p in enumerate(NAMES):rows.append(pd.DataFrame(dict(cell_id=ids,x_um=xy[:,0],y_um=xy[:,1],radius_um=rad,program=p,observed=actual[:,s,k],predicted=point[:,s,k],q05=lo[:,s,k],q95=hi[:,s,k])))
                pd.concat(rows).to_csv(out/'maps'/f'{slide}.csv.gz',index=False,compression='gzip')
        a=pd.DataFrame(observed);cols=['n','mae','pearson','crps','coverage90','interval_width','energy_joint'];j=ref.merge(a,on=keys,validate='one_to_one',suffixes=('_ref','_check'))
        if len(j)!=len(ref) or len(j)!=len(a):raise ValueError('Missing metric keys')
        errors={}
        for col in cols:
            x=j[col+'_ref'];y=j[col+'_check'];
            if not np.allclose(x,y,equal_nan=True,atol=1e-6,rtol=1e-6):raise ValueError(f'Metric mismatch {col}')
            errors[col]=float(np.nanmax(abs(x-y))) if (x-y).notna().any() else None
        write_json(out/'verification.json',dict(shards=len(index),model_region_rows=total,metrics=len(j),max_count_error=max_count,max_shell_error=max_shell,metric_errors=errors,map_model=maps_model,scope='export verification, not raw image/matrix reproduction'))
        log(f'[verified] shards={len(index)} model_region_rows={total} metrics={len(j)} errors={errors}')
