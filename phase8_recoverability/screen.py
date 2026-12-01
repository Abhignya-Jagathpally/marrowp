"""Descriptive spatial measurement of the failed nine-gene therapeutic candidate.
No model fitting, response inference, or endpoint selection.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
LOCK = 'f01d3b17c959aed3a35f7d60987bfb84d57b7ceb58ee7e044523c5ec62c987da'
DEV = {f'GSM{i}' for i in range(9035029,9035039)}
EXT = {'GSM10001168','GSM10001169','GSM10001172'}

def log(s): print(s,flush=True)
def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()

def load():
    p=HERE/'locked_program.json'
    if sha(p)!=LOCK: raise ValueError('Frozen program hash mismatch')
    d=json.loads(p.read_text()); u=d['universe']; w=d['weights']
    if len(u)!=292 or len(set(u))!=292 or len(w)!=9 or not set(w)<=set(u) or set(w.values())!={-1,1}: raise ValueError('Invalid frozen program')
    return u,np.array([w.get(g,0) for g in u],float)

class RankScreen:
    def __init__(self, weights, repeats=10, min_cells=5, seed=7):
        self.w=np.asarray(weights,float); self.repeats=repeats; self.min_cells=min_cells; self.seed=seed
        if not np.count_nonzero(self.w) or repeats<2 or min_cells<1: raise ValueError('Invalid parameters')

    def scores(self,a):
        a=np.asarray(a); good=a.sum(axis=1)>0
        result=np.full(len(a),np.nan)
        result[good]=(rankdata(a[good],axis=1,method='average')/(a.shape[1]+1))@self.w/np.count_nonzero(self.w)
        return result

    def aggregate(self,c,xy,scale,offset):
        if c.shape[0]!=len(xy) or c.shape[1]!=len(self.w) or not np.isfinite(xy).all(): raise ValueError('Invalid matrix or coordinates')
        tile,groups=np.unique(np.floor(xy/scale+offset).astype(np.int64),axis=0,return_inverse=True)
        n=np.bincount(groups,minlength=len(tile)); eligible=n>=self.min_cells
        A=sparse.csr_matrix((np.ones(len(groups),dtype=np.int64),(groups,np.arange(len(groups)))),shape=(len(tile),len(groups)))
        return tile[eligible],n[eligible],(A@c.astype(np.int64))[eligible].toarray()

    def summarize(self,a,rng):
        s=self.scores(a); depth=a.sum(1); nvalid=int(np.isfinite(s).sum()); stats=[]; support=[]
        for _ in range(self.repeats):
            x=rng.binomial(a,.5); y=a-x
            sx,sy=self.scores(x),self.scores(y); ok=np.isfinite(sx)&np.isfinite(sy); support.append(int(ok.sum()))
            if ok.sum()>=3 and np.ptp(sx[ok])>0 and np.ptp(sy[ok])>0: stats.append(float(spearmanr(sx[ok],sy[ok]).statistic))
        q=np.quantile(s[np.isfinite(s)],[.25,.5,.75]) if nvalid else [np.nan]*3
        return dict(regions=len(a),positive_depth=nvalid,median_depth=float(np.median(depth)) if len(a) else np.nan,
                    score_q25=q[0],score_median=q[1],score_q75=q[2],score_iqr=q[2]-q[0],
                    median_rank_genes_detected=float(np.median((a>0).sum(1))) if len(a) else np.nan,
                    median_program_genes_detected=float(np.median((a[:,self.w!=0]>0).sum(1))) if len(a) else np.nan,
                    valid_split_repeats=len(stats),median_split_spearman=float(np.median(stats)) if stats else np.nan,
                    median_split_support=float(np.median(support)))

    def run(self,manifest,out,cohort,universe):
        from marrow.data.xenium import XeniumReader
        rows=json.loads(manifest.read_text()); expected=DEV if cohort=='development' else EXT
        if len(rows)!=len(expected) or {r['slide'] for r in rows}!=expected: raise ValueError(f'Expected exact {cohort} accession set: {sorted(expected)}')
        if out.exists(): raise ValueError('Output already exists; preserve original run')
        out.mkdir(parents=True); results=[]; detection=[]; provenance=[]
        for i,r in enumerate(sorted(rows,key=lambda x:x['slide'])):
            slide=r['slide']; mp=manifest.parent/r['matrix']; cp=manifest.parent/r['cells']; c,genes,ids=XeniumReader.matrix(mp)
            missing=set(universe)-set(genes)
            if missing: raise ValueError(f'{slide}: missing frozen ranking genes: {sorted(missing)}')
            ix=pd.Index(genes).get_indexer(universe); c=c[:,ix].astype(np.int64); c.sum_duplicates(); c.eliminate_zeros()
            cells=pd.read_parquet(cp) if cp.suffix=='.parquet' else pd.read_csv(cp,dtype={'cell_id':str})
            if cells.cell_id.isna().any() or cells.cell_id.duplicated().any(): raise ValueError('Missing or duplicate coordinate IDs')
            order=pd.Index(cells.cell_id.astype(str)).get_indexer(ids)
            if (order<0).any() or len(cells)!=len(ids): raise ValueError('Matrix and coordinates must have identical cell IDs')
            xy=cells[['x_centroid','y_centroid']].to_numpy(float)[order]
            log(f'[align] {slide} cells={len(ids)} ranking_genes={c.shape[1]} nnz={c.nnz}')
            for j,g in enumerate(universe):
                v=c[:,j]; detection.append(dict(slide=slide,gene=g,weight=self.w[j],cells=len(ids),detected_cells=v.count_nonzero(),transcripts=int(v.sum())))
            for scale in (32,64,128):
                for offset in (0,.5):
                    tile,n,a=self.aggregate(c,xy,scale,offset)
                    m=self.summarize(a,np.random.default_rng(np.random.SeedSequence([self.seed,i,scale,int(2*offset)])))
                    results.append(dict(slide=slide,patient=r.get('patient'),scale_um=scale,grid_offset_fraction=offset,**m)); log(f'[regions] {slide} scale={scale} offset={offset} {m}')
            provenance.append(dict(slide=slide,patient=r.get('patient'),matrix_sha256=sha(mp),cells_sha256=sha(cp)))
        df=pd.DataFrame(results); df.to_csv(out/'region_reliability.csv',index=False); pd.DataFrame(detection).to_csv(out/'gene_detection.csv',index=False)
        # Require both grids to have a defined correlation; no optimistic skip of a missing grid.
        robust=df.groupby(['slide','scale_um'],as_index=False).agg(grids=('median_split_spearman','count'),worst_grid_rho=('median_split_spearman','min'))
        robust.loc[robust.grids!=2,'worst_grid_rho']=np.nan; robust.to_csv(out/'robust_reliability.csv',index=False)
        (out/'audit.json').write_text(json.dumps(dict(cohort=cohort,program_sha256=LOCK,manifest_sha256=sha(manifest),n_slides=len(rows),repeats=self.repeats,min_cells=self.min_cells,seed=self.seed,provenance=provenance,interpretation='Exploratory measurement only: candidate failed human therapeutic screen; not a validated resistance biomarker; split-half is not biological replication; patient identity not certified'),indent=2)+'\n')
        log(f'[export] {len(df)} grid-level records, {len(robust)} robust records, {len(detection)} gene-level records')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cohort',choices=['development','external'],default='development'); a=p.parse_args(); u,w=load();RankScreen(w).run(a.manifest,a.out,a.cohort,u)
