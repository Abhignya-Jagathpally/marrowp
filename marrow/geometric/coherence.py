"""Shared-cell reconciliation of anchor shell mass predictions.

Uses assay-defined original support; all held-out molecular values are excluded
from projection except the previously fixed RNA-QC membership of the support.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from marrow.biology.screen.main import matrix, Neighborhood
from marrow.common import digest,log,write_json
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.shells import ShellSimplex
from marrow.geometric.design import WeightedRidge,balanced_weights
from marrow.geometric.study import Reporter,TissueGraph


class SharedSupport:
    def __init__(self,xy,centers):
        self.centers=np.asarray(centers)
        nested=[Neighborhood.adjacency(xy,self.centers,r) for r in (0,30,64)]
        blocks=[nested[0],nested[1]-nested[0],nested[2]-nested[1]]
        for b in blocks:
            if (b.data<0).any():raise ValueError('Neighborhoods must nest')
            b.eliminate_zeros()
        # Interleave shell rows by anchor: [i0 shell0, i0 shell1, i0 shell2, ...].
        n=len(centers);order=np.arange(3*n).reshape(3,n).T.ravel()
        self.incidence=sparse.vstack(blocks,format='csr')[order].astype('float32')
        self.covered=np.flatnonzero(self.incidence.getnnz(axis=0)>0)
        self.incidence=self.incidence[:,self.covered].tocsr()
        self.size=np.asarray(self.incidence.sum(1)).ravel()
        self.normalized=(sparse.diags(1/np.maximum(self.size,1))@self.incidence).tocsr()
        self.n=n
        self.stats=dict(anchors=n,source_cells=len(xy),covered_cells=len(self.covered),edges=int(self.incidence.nnz),empty_shells=int((self.size==0).sum()))

    def aggregate(self,field):
        # field shape [draw, covered cell, molecular category]
        if field.ndim!=3 or field.shape[1:]!=(len(self.covered),6):raise ValueError('Unexpected shared field')
        a=self.incidence@field.transpose(1,0,2).reshape(len(self.covered),-1)
        return a.reshape(self.n,3,len(field),6).transpose(2,0,1,3)

    def fit(self,mass,depth,prior,iterations=40,ridge=.05):
        mass=np.asarray(mass,dtype='float32');depth=np.asarray(depth,dtype='float32');prior=np.asarray(prior,dtype='float32')
        if mass.ndim!=4 or mass.shape[1:]!=(self.n,3,6) or depth.shape!=(self.n,) or prior.shape!=(6,) or not np.isfinite(mass).all() or (mass<0).any() or not np.allclose(mass.sum((-1,-2)),1,atol=1e-6) or (depth<=0).any() or not np.isfinite(depth).all() or not np.isfinite(prior).all() or (prior<=0).any() or iterations<1 or ridge<=0:raise ValueError('Invalid reconciliation inputs')
        target=mass*depth[None,:,None,None]
        t=(target.transpose(1,2,0,3).reshape(3*self.n,-1)/np.maximum(self.size[:,None],1)).astype('float32')
        b=self.normalized;bt=b.T.tocsr();x0=np.tile(prior,len(mass))[None,:];x=np.broadcast_to(x0,(len(self.covered),6*len(mass))).copy()
        rhs=bt@t+ridge*x0
        def obj(x):return .5*float(np.square(b@x-t).sum()+ridge*np.square(x-x0).sum())
        before=obj(x)
        for _ in range(iterations):
            x=np.maximum(x*rhs/np.maximum(bt@(b@x)+ridge*x,1e-12),1e-9)
        after=obj(x)
        if not np.isfinite(x).all() or after>before+1e-5*max(before,1):raise ValueError('Reconciliation objective did not decrease')
        field=x.reshape(len(self.covered),len(mass),6).transpose(1,0,2)
        shell=self.aggregate(field);reconciled=shell/shell.sum((-1,-2),keepdims=True)
        stats=dict(objective_before=before,objective_after=after,mean_shell_mass_change=float(np.abs(mass-reconciled).mean()),empty_shell_requested_mass=float(mass.reshape(len(mass),-1,6)[:,self.size==0].sum(axis=(1,2)).mean()))
        return reconciled,field,stats

    @classmethod
    def from_raw(cls,cache,sid,row,base):
        meta=next(x for x in cache.audit['slides'] if x['slide']==sid);ix=np.flatnonzero(cache.slide==sid)
        mp=(base/row['matrix']).resolve();cp=(base/row['cells']).resolve()
        if digest(mp)!=meta['sources']['matrix'] or digest(cp)!=meta['sources']['cells']:raise ValueError(f'{sid}: original raw sources differ')
        panel=ProgramPanel();x,genes,ids=matrix(mp);loc={g:i for i,g in enumerate(genes)};x=x[:,[loc[g] for g in panel.genes]].tocsr();depth=np.asarray(x.sum(1)).ravel()
        c=pd.read_parquet(cp) if str(cp).endswith('.parquet') else pd.read_csv(cp,dtype={'cell_id':str});j=pd.Index(c.cell_id).get_indexer(ids)
        if len(c)!=len(ids) or c.cell_id.duplicated().any() or (j<0).any():raise ValueError('Raw coordinate IDs differ')
        xy=c[['x_centroid','y_centroid']].to_numpy(float)[j];support=cache.audit['config']['support']
        if support not in ('original_qc','all_cells'):raise ValueError('Unknown raw support')
        keep=(depth>=60)&(np.diff(x.indptr)>=50) if support=='original_qc' else np.ones(len(ids),bool)
        xy=xy[keep];ids=ids[keep];x=x[keep];depth=depth[keep]
        centers=pd.Index(ids).get_indexer(cache.data['ids'][ix])
        if (centers<0).any() or not np.array_equal(xy[centers],cache.data['xy'][ix]):raise ValueError('Raw anchor mismatch')
        obj=cls(xy,centers)
        # Verify exact reconstruction using observed counts, then discard them. They are NOT projection inputs.
        num=(x@panel.matrix).toarray();integer=np.column_stack((num,depth-num.sum(1)))
        # The sparse incidence is float32 for projection; use integer arithmetic for the audit.
        raw=obj.incidence.astype('int64')@integer[obj.covered];cum=raw.reshape(len(ix),3,6).cumsum(1)
        if not np.array_equal(cum,cache.data['counts'][ix]):raise ValueError('Raw counts do not reproduce frozen cache')
        return obj,ids[obj.covered],xy[obj.covered]


class CoherentStudy:
    def run(self,cache,manifest,run,out,models,iterations=40,ridge=.05,batch=4):
        path=Path(manifest);sources=json.loads(path.read_text());lookup={r['slide']:r for r in sources}
        if len(lookup)!=len(sources) or not models or len(set(models))!=len(models) or batch<1:raise ValueError('Invalid source/model selection')
        run=Path(run);audit=json.loads((run/'audit.json').read_text());index=json.loads((run/'prediction_index.json').read_text())
        if audit['cache_sha256']!=digest(cache.path/'manifest.json') or audit.get('dominant_exclusions'):raise ValueError('Projection requires original frozen target definitions')
        out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'shared_fields').mkdir();stats=[];fields=[];groups=cache.group
        graphs={sid:(ix,TissueGraph.build(cache.data['xy'][ix],audit['config']['radius_um'],audit['config']['neighbors'])) for sid in sorted(set(cache.slide)) for ix in [np.flatnonzero(cache.slide==sid)]}
        reporter=Reporter(out,cache,graphs,audit['config']);
        pd.DataFrame([dict(slide=sid,**g.diagnostics) for sid,(_,g) in graphs.items()]).to_csv(out/'graph.csv',index=False)
        geom=cache.data['geometry'].reshape(len(groups),-1);depth=cache.data['counts'][:,2].sum(-1)
        selected=[r for r in index if r['model'] in models]
        expected={(m,sid) for m in models for sid in graphs};actual={(r['model'],r['slide']) for r in selected}
        if expected!=actual or len(selected)!=len(expected):raise ValueError('Missing or duplicate chosen prediction files')
        for sid,(ix,_) in graphs.items():
            support,ids,xy=SharedSupport.from_raw(cache,sid,lookup[sid],path.parent);log(f'[shared support] {sid} {support.stats}')
            records=[r for r in selected if r['slide']==sid]
            fold=records[0]['fold'];f=audit['folds'][fold];tr=np.flatnonzero(np.isin(groups,f['train']))
            if groups[ix[0]] in groups[tr] or groups[ix[0]] not in f['test'] or any(r['fold']!=fold for r in records):raise ValueError('Fold mismatch')
            # Only training depths are passed to the predictor. Held-out depth is used in reporting only.
            model=WeightedRidge(audit['config']['ridge_alpha']).fit(geom[tr],np.log1p(depth[tr,None]),groups[tr]);d=np.expm1(model.predict(geom[ix]).ravel().clip(np.log1p(max(1,float(depth[tr].min()))),np.log1p(float(depth[tr].max()))))
            # Prior per-cell category counts estimated using training anchors, with small positive smoothing.
            w=balanced_weights(groups[tr]);prior=np.average(cache.data['counts'][tr,0],axis=0,weights=w).astype('float32')+1e-3
            for rec in records:
                p=run/'draws'/rec['file']
                if p.parent.resolve()!=(run/'draws').resolve() or p.stat().st_size!=rec['bytes'] or digest(p)!=rec['sha256']:raise ValueError('Corrupted field export')
                with np.load(p,allow_pickle=False) as z:
                    if 'mass' not in z or not np.array_equal(z['ids'],cache.data['ids'][ix]):raise ValueError('Missing mass or anchor mismatch')
                    original=z['mass'];before=z['draws']
                start=time.perf_counter();m=[];values=[];chunks=[]
                for first in range(0,len(original),batch):
                    a,x,s=support.fit(original[first:first+batch],d,prior,iterations,ridge);m.append(a);values.append(x);chunks.append(s)
                mass=np.concatenate(m);field=np.concatenate(values);recon=ProgramPanel.with_union(ShellSimplex.scores(torch.from_numpy(mass)).numpy());label=rec['model']+':shared'
                # The same cell field generates every overlapping neighborhood in each draw.
                file=out/'shared_fields'/f'{sid}_{rec["model"].replace(":","_")}.npz'
                np.savez_compressed(file,ids=ids.astype(str),xy=xy,field=field,predicted_depth=d,anchor_ids=cache.data['ids'][ix])
                fields.append(dict(file=file.name,slide=sid,model=rec['model'],bytes=file.stat().st_size,sha256=digest(file)))
                reporter.write(fold,rec['model'],ix,before,0,0,original)
                reporter.write(fold,label,ix,recon,time.perf_counter()-start,0,mass)
                stats.append(dict(slide=sid,model=rec['model'],**support.stats,depth_mae=float(np.abs(d-depth[ix]).mean()),depth_pred_median=float(np.median(d)),objective_before=sum(s['objective_before'] for s in chunks),objective_after=sum(s['objective_after'] for s in chunks),mean_shell_mass_change=float(np.mean([s['mean_shell_mass_change'] for s in chunks])),empty_shell_requested_mass=float(np.mean([s['empty_shell_requested_mass'] for s in chunks]))))
        n,shards=reporter.finish();frame=pd.read_csv(out/'primary.csv');paired=[]
        for m in models:
            a=frame[frame.model==m].set_index('slide');b=frame[frame.model==m+':shared'].set_index('slide')
            for sid in sorted(a.index):paired.append(dict(model=m,slide=sid,pearson_gain=b.loc[sid,'pearson']-a.loc[sid,'pearson'],mae_gain=a.loc[sid,'mae']-b.loc[sid,'mae'],crps_gain=a.loc[sid,'crps']-b.loc[sid,'crps']))
        pd.DataFrame(paired).to_csv(out/'reconciliation_contrasts.csv',index=False);pd.DataFrame(stats).to_csv(out/'reconciliation.csv',index=False);write_json(out/'shared_index.json',fields)
        write_json(out/'audit.json',dict(scope='shared-cell reconciliation on frozen assay-QC support; predicted depth; not standalone image inference',cache_sha256=audit['cache_sha256'],config=audit['config'],folds=audit['folds'],metrics=n,prediction_files=shards,raw_manifest_sha256=digest(path),iterations=iterations,ridge=ridge,models=models,shared_fields=len(fields)))
        log(f'[complete shared] metrics={n} prediction_files={shards} fields={len(fields)}')
