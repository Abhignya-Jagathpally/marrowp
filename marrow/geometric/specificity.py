"""Reconstruct exact cached count support before dominant-gene exclusions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from marrow.biology.screen.main import matrix, Neighborhood
from marrow.multiscale.programs import ProgramPanel
from marrow.common import digest,log


class DominantGeneAudit:
    def run(self,cache,manifest,out,exclude=()):
        path=Path(manifest);rows=json.loads(path.read_text());lookup={r['slide']:r for r in rows}
        if len(lookup)!=len(rows):raise ValueError('Duplicate raw source')
        panel=ProgramPanel();programs={'FRZB':0,'IRF4':1};exclude=tuple(exclude)
        if len(set(exclude))!=len(exclude) or set(exclude)-set(programs):raise ValueError('Only prespecified FRZB/IRF4 exclusions allowed')
        counts=cache.data['counts'].copy();results=[];support=cache.audit['config']['support']
        for meta in cache.audit['slides']:
            sid=meta['slide'];r=lookup[sid];ix=np.flatnonzero(cache.slide==sid)
            mp=(path.parent/r['matrix']).resolve();cp=(path.parent/r['cells']).resolve()
            for k,p in [('matrix',mp),('cells',cp)]:
                if digest(p)!=meta['sources'][k]:raise ValueError(f'Raw source differs: {sid} {k}')
            x,genes,ids=matrix(mp);idx={g:i for i,g in enumerate(genes)};x=x[:,[idx[g] for g in panel.genes]].tocsr();depth=np.asarray(x.sum(1)).ravel()
            c=pd.read_parquet(cp) if str(cp).endswith('.parquet') else pd.read_csv(cp,dtype={'cell_id':str});order=pd.Index(c.cell_id).get_indexer(ids)
            if len(c)!=len(ids) or c.cell_id.duplicated().any() or (order<0).any():raise ValueError('Barcode mismatch')
            xy=c[['x_centroid','y_centroid']].to_numpy(float)[order];keep=(depth>=60)&(np.diff(x.indptr)>=50) if support=='original_qc' else np.ones(len(ids),bool)
            x=x[keep];depth=depth[keep];xy=xy[keep];ids=ids[keep];centers=pd.Index(ids).get_indexer(cache.data['ids'][ix]);
            if (centers<0).any() or not np.array_equal(xy[centers],cache.data['xy'][ix]):raise ValueError('Cached anchors differ')
            num=(x@panel.matrix).toarray();gene=x[:,[panel.genes.index(g) for g in programs]].toarray()
            for s,radius in enumerate(panel.scales):
                a=Neighborhood.adjacency(xy,centers,radius);n=a@num;d=a@depth;orig=np.column_stack((n,d-n.sum(1)))
                if not np.array_equal(orig,counts[ix,s]):raise ValueError(f'Original counts mismatch {sid} {radius}')
                g=a@gene
                for j,(name,pi) in enumerate(programs.items()):
                    total=int(n[:,pi].sum());gc=int(g[:,j].sum())
                    results.append(dict(slide=sid,radius_um=radius,gene=name,program=panel.names[pi],anchors=len(ix),program_transcripts=total,gene_transcripts=gc,pooled_fraction=gc/total if total else np.nan))
                    if name in exclude:
                        counts[ix,s,pi]-=g[:,j];counts[ix,s,5]+=g[:,j]
                log(f'[specificity] {sid} {radius} verified={len(ix)} excluded={list(exclude)}')
        if (counts<0).any() or not np.array_equal(counts.sum(-1),cache.data['counts'].sum(-1)):raise ValueError('Exclusions changed total depth or generated negative counts')
        out=Path(out);out.mkdir(parents=True,exist_ok=False);pd.DataFrame(results).to_csv(out/'dominance.csv',index=False)
        cache.data['counts']=counts;cache.y=np.log1p(1e4*counts[...,:5]/counts.sum(-1,keepdims=True)).astype('float32');cache.dominant_exclusions=list(exclude)
        return cache
