"""Verify every field draw locally and produce compact per-model/per-slide receipts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from marrow.common import digest,write_json,log
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.shells import ShellSimplex
from marrow.multiscale.human import NAMES,SCALES
from marrow.multiscale.validation import patient_metrics
from marrow.geometric.study import SpatialPairs


class FieldAudit:
    def run(self,run,out):
        run=Path(run);out=Path(out);out.mkdir(parents=True,exist_ok=False)
        index=json.loads((run/'prediction_index.json').read_text());audit=json.loads((run/'audit.json').read_text());ref=pd.read_csv(run/'metrics.csv');vref=pd.read_csv(run/'variogram.csv')
        if len(index)!=audit['prediction_files'] or len({x['file'] for x in index})!=len(index):raise ValueError('Invalid file index')
        support={};rows=[];spatial=[];max_mass=0.;total=0;seed=audit['config']['seed'];slides=sorted({x['slide'] for x in index})
        for r in index:
            p=run/'draws'/r['file']
            if p.parent.resolve()!=(run/'draws').resolve() or p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:raise ValueError(f'Invalid prediction file {p}')
            with np.load(p,allow_pickle=False) as z:
                ids,xy,c,a,d=[z[k] for k in ('ids','xy','counts','actual','draws')]
                expected=ProgramPanel.with_union(np.log1p(1e4*c[...,:5]/c.sum(-1,keepdims=True)).astype('float32'))
                if not np.array_equal(a,expected) or len(ids)!=r['rows'] or len(set(ids))!=len(ids) or (c<0).any() or not np.equal(c,np.floor(c)).all():raise ValueError('Counts or anchors differ')
                if not np.isfinite(d).all() or (d<0).any():raise ValueError('Invalid draw')
                if 'mass' in z:
                    m=z['mass'];pred=ProgramPanel.with_union(ShellSimplex.scores(torch.as_tensor(m)).numpy());max_mass=max(max_mass,float(np.max(abs(pred-d))))
                    if (m<0).any() or not np.allclose(m.sum((-1,-2)),1,atol=1e-6) or not np.allclose(d,pred,atol=1e-6,rtol=1e-6):raise ValueError('Shell mass invariant failed')
                sid=r['slide'];key=(ids,xy,c,a)
                if sid in support and not all(np.array_equal(x,y) for x,y in zip(key,support[sid])):raise ValueError('Common support mismatch')
                support[sid]=key;total+=len(ids)
                for q in patient_metrics(a,d,np.repeat(sid,len(ids)),NAMES,SCALES):
                    q.pop('patient');rows.append(dict(fold=r['fold'],model=r['model'],slide=sid,**q))
                for q in SpatialPairs(xy,seed+slides.index(sid),audit['config']['pair_cap']).scores(a,d):spatial.append(dict(fold=r['fold'],model=r['model'],slide=sid,**q))
        def compare(a,b,keys,cols):
            j=a.merge(b,on=keys,suffixes=('_ref','_check'),validate='one_to_one')
            if len(j)!=len(a) or len(j)!=len(b):raise ValueError('Metric key mismatch')
            err={}
            for col in cols:
                x,y=j[col+'_ref'],j[col+'_check'];
                if not np.allclose(x,y,atol=2e-6,rtol=2e-6,equal_nan=True):raise ValueError(f'Metric mismatch {col}')
                err[col]=float((x-y).abs().max()) if (x-y).notna().any() else None
            return err
        error=compare(ref,pd.DataFrame(rows),['fold','model','slide','radius_um','program'],['n','pearson','mae','crps','coverage90','interval_width','energy_joint'])
        spatial_error=compare(vref,pd.DataFrame(spatial),['fold','model','slide','lo_um','hi_um'],['pairs','variogram','observed_increment','predicted_increment'])
        shared_count=0;shared_error=0.
        if (run/'shared_index.json').is_file():
            from marrow.geometric.coherence import SharedSupport
            entries=json.loads((run/'shared_index.json').read_text())
            if len(entries)!=audit['shared_fields'] or len({x['file'] for x in entries})!=len(entries):raise ValueError('Invalid shared index')
            for rec in entries:
                path=run/'shared_fields'/rec['file']
                if path.parent.resolve()!=(run/'shared_fields').resolve() or path.stat().st_size!=rec['bytes'] or digest(path)!=rec['sha256']:raise ValueError('Shared field hash mismatch')
                sid=rec['slide'];ids,xy,_,_=support[sid]
                with np.load(path,allow_pickle=False) as z:
                    cell=z['ids'];coord=z['xy'];field=z['field'];center=pd.Index(cell).get_indexer(ids)
                    if len(set(cell))!=len(cell) or (center<0).any() or not np.array_equal(ids,z['anchor_ids']) or not np.array_equal(coord[center],xy) or not np.isfinite(field).all() or (field<0).any():raise ValueError('Invalid shared field support')
                    shared=SharedSupport(coord,center)
                    if len(shared.covered)!=len(cell):raise ValueError('Unexpected uncovered stored cells')
                    shell=shared.aggregate(field);mass=shell/shell.sum((-1,-2),keepdims=True)
                q=[x for x in index if x['model']==rec['model']+':shared' and x['slide']==sid]
                if len(q)!=1:raise ValueError('Missing shared predictions')
                with np.load(run/'draws'/q[0]['file'],allow_pickle=False) as z:
                    error_mass=float(np.abs(mass-z['mass']).max());shared_error=max(shared_error,error_mass)
                    if not np.allclose(mass,z['mass'],atol=2e-6,rtol=2e-6):raise ValueError('Overlapping-support reconstruction mismatch')
                shared_count+=1
        receipt=dict(files=len(index),model_anchor_rows=total,metrics=len(rows),spatial_rows=len(spatial),max_shell_error=max_mass,shared_fields_verified=shared_count,max_shared_error=shared_error,metric_errors=error,spatial_errors=spatial_error,scope='local export reproduction; not raw image or biological validation')
        write_json(out/'verification.json',receipt);log(f'[verified] {receipt}')
        # Compact summaries are enough to transfer for audit; original draws stay on server.
        for file in ('primary.csv','summary.csv','contrasts.csv','variogram.csv','graph.csv','audit.json'):
            (out/file).write_bytes((run/file).read_bytes())
        for file in ('reconciliation.csv','reconciliation_contrasts.csv','shared_index.json'):
            if (run/file).is_file():(out/file).write_bytes((run/file).read_bytes())
        write_json(out/'sha256.json',{p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()})
