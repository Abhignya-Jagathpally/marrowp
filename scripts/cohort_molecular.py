"""Matrix/coordinate-only, descriptive molecular feasibility; no morphology or outcome inference."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marrow.data.xenium import XeniumReader

MM = {f'GSM{i}' for i in range(9035029, 9035039)}
SCALES = (32, 64, 128)

def log(s): print(s, flush=True)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def panel(path):
    with h5py.File(path, 'r') as f:
        a=f['matrix/features']; g=a['name'].asstr()[:]
        if 'feature_type' in a: g=g[a['feature_type'].asstr()[:]=='Gene Expression']
    if len(set(g)) != len(g): raise ValueError(f'Duplicate gene symbols: {path}')
    return set(g)

class MolecularScaleScreen:
    def __init__(self, repeats=10, seed=7, min_cells=5):
        if repeats<2 or min_cells<1: raise ValueError('Invalid repeats or minimum cells')
        self.repeats, self.seed, self.min_cells = repeats, seed, min_cells

    @staticmethod
    def align(counts, ids, cells):
        if cells.cell_id.isna().any() or cells.cell_id.duplicated().any(): raise ValueError('Missing/duplicate coordinate IDs')
        index=pd.Index(cells.cell_id.astype(str)).get_indexer(ids)
        if (index<0).any() or len(cells)!=len(ids): raise ValueError('Matrix and coordinates must have identical barcode sets; investigate discrepancy')
        xy=cells[['x_centroid','y_centroid']].to_numpy(float)[index]
        if not np.isfinite(xy).all(): raise ValueError('Nonfinite coordinates')
        return xy

    def summarize(self, c,t, groups, rng):
        n=np.bincount(groups); keep=n>=self.min_cells
        a=np.bincount(groups,weights=c).astype(np.int64)[keep]
        total=np.bincount(groups,weights=t).astype(np.int64)[keep]
        if (a>total).any() or (a<0).any(): raise ValueError('Invalid program/denominator counts')
        valid=total>0
        z=[]; support=[]; half_positive=[]
        for _ in range(self.repeats):
            x=rng.binomial(a,.5); o=rng.binomial(total-a,.5)
            d=x+o; e=total-d; y=a-x
            good=(d>0)&(e>0)
            u=x[good]/d[good]; v=y[good]/e[good]
            support.append(int(good.sum())); half_positive.append(int(((x>0)&(y>0)&good).sum()))
            if len(u)>=3 and np.ptp(u)>0 and np.ptp(v)>0: z.append(float(spearmanr(u,v).statistic))
        return dict(regions=int(len(a)),positive_depth=int(valid.sum()),positive_regions=int((a>0).sum()),
                    detected_fraction=float((a[valid]>0).mean()) if valid.any() else None,
                    target_transcripts=int(a.sum()),median_depth=float(np.median(total)) if len(total) else None,
                    valid_split_repeats=len(z),median_split_spearman=float(np.median(z)) if z else None,
                    median_split_support=float(np.median(support)),median_both_halves_positive=float(np.median(half_positive)))

    def run(self, manifest, candidates, out, allow_subset=False, universe=None):
        manifest=Path(manifest); candidates=Path(candidates); out=Path(out); out.mkdir(parents=True,exist_ok=True)
        rows=json.loads(manifest.read_text()); slides=[r['slide'] for r in rows]
        if not rows or len(set(slides))!=len(slides): raise ValueError('Expected unique nonempty slides')
        if not allow_subset and set(slides)!=MM: raise ValueError('All ten NDMM samples required; --allow-subset for incomplete exploratory or external screens')
        paths=lambda r,k: manifest.parent/r[k]
        panels=[panel(paths(r,'matrix')) for r in rows]; measured=set.intersection(*panels)
        common=measured
        if universe is not None:
            frozen=json.loads(Path(universe).read_text())
            if not isinstance(frozen,list) or not frozen or any(not isinstance(g,str) or not g for g in frozen) or len(set(frozen))!=len(frozen): raise ValueError('Expected a nonempty unique list of denominator genes')
            common=set(frozen)
            if not common<=measured: raise ValueError(f'Frozen denominator absent from at least one matrix: {sorted(common-measured)}')
        log(f'[denominator] measured_common={len(measured)} selected={len(common)}; no expression-driven filtering')
        programs=json.loads(candidates.read_text())['programs']
        if not programs or any(not isinstance(v,list) or not v or len(v)!=len(set(v)) for v in programs.values()): raise ValueError('Only explicit unique unweighted abundance sets supported')
        complete={k:v for k,v in programs.items() if set(v)<=common}
        if not common: raise ValueError('Empty shared panel')
        log(f'[panel] samples={len(rows)} shared={len(common)} complete_endpoints={len(complete)}/{len(programs)}; zero counts do not remove genes')
        genes=sorted(set(g for v in programs.values() for g in v)); result=[]; detection=[]; provenance=[]
        for slide_index,row in enumerate(rows):
            slide=row['slide']; matrix=paths(row,'matrix'); cellsfile=paths(row,'cells')
            counts,names,ids=XeniumReader.matrix(matrix); idx={g:i for i,g in enumerate(names)}
            if not len(ids): raise ValueError(f'{slide}: empty matrix')
            counts=counts.astype(np.int64); counts.sum_duplicates(); counts.eliminate_zeros()
            cells=pd.read_csv(cellsfile,dtype={'cell_id':str}) if not str(cellsfile).endswith(('.parquet','.parquet.gz')) else pd.read_parquet(cellsfile)
            xy=self.align(counts,ids,cells)
            t=np.asarray(counts[:,[idx[g] for g in sorted(common)]].sum(1)).ravel()
            log(f'[align] {slide}: counts={counts.shape} nnz={counts.nnz} matched={len(ids)}/{len(cells)} median_shared_depth={np.median(t):.1f} zero_depth={(t==0).sum()}')
            for g in genes:
                v=counts[:,idx[g]] if g in idx else None
                detection.append(dict(slide=slide,patient=row.get('patient'),gene=g,present=v is not None,cells=len(ids),detected_cells=v.count_nonzero() if v is not None else None,transcripts=int(v.sum()) if v is not None else None,detected_fraction=v.count_nonzero()/len(ids) if v is not None else None))
            c={k:np.asarray(counts[:,[idx[g] for g in v]].sum(1)).ravel() for k,v in complete.items()}
            for scale in SCALES:
                for offset in (0,.5):
                    _, groups=np.unique(np.floor(xy/scale+offset).astype(np.int64),axis=0,return_inverse=True)
                    for j,(k,a) in enumerate(c.items()):
                        rng=np.random.default_rng(np.random.SeedSequence([self.seed,slide_index,scale,int(offset*2),j]))
                        r=self.summarize(a,t,groups,rng); result.append(dict(slide=slide,patient=row.get('patient'),program=k,scale_um=scale,grid_offset_fraction=offset,**r))
                    log(f'[regions] {slide} {scale}um offset={offset}: occupied={len(np.unique(groups))} eligible={(np.bincount(groups)>=self.min_cells).sum()} endpoints={len(c)}')
            provenance.append(dict(slide=slide,patient=row.get('patient'),matrix_sha256=sha(matrix),cells_sha256=sha(cellsfile)))
        df=pd.DataFrame(result); pd.DataFrame(detection).to_csv(out/'gene_detection.csv',index=False); df.to_csv(out/'region_reliability.csv',index=False)
        if len(df):
            summary=df.groupby(['program','scale_um','grid_offset_fraction'],as_index=False).agg(samples=('slide','nunique'),samples_with_reliability=('median_split_spearman','count'),median_sample_reliability=('median_split_spearman','median'),min_sample_reliability=('median_split_spearman','min'),median_positive_regions=('positive_regions','median'),median_detection=('detected_fraction','median'))
            summary.to_csv(out/'cohort_summary.csv',index=False)
        report=dict(slides=len(rows),intersection=sorted(common),measured_intersection=sorted(measured),universe_sha256=sha(universe) if universe is not None else None,candidate_genes=genes,missing=sorted(set(genes)-measured),outside_selected_universe=sorted(set(genes)-common),compatible_programs=list(complete),excluded_programs={k:sorted(set(v)-common) for k,v in programs.items() if k not in complete},patient_mapping_review_required=True,manifest_sha256=sha(manifest),candidates_sha256=sha(candidates),min_cells=self.min_cells,repeats=self.repeats,seed=self.seed,provenance=provenance,interpretation='Descriptive measurement screen only; no prediction, no p-values, no automated endpoint promotion. Coordinates assumed Xenium micrometers, not image registration.')
        (out/'panel_report.json').write_text(json.dumps(report,indent=2)+'\n')
        log(f'[export] samples={len(rows)} gene_rows={len(detection)} regional_rows={len(df)}; no confirmatory inference')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True); p.add_argument('--candidates',default='resources/human_candidates.json'); p.add_argument('--out',required=True); p.add_argument('--allow-subset',action='store_true'); p.add_argument('--repeats',type=int,default=10); p.add_argument('--universe',help='JSON list of frozen denominator genes'); a=p.parse_args(); MolecularScaleScreen(a.repeats).run(a.manifest,a.candidates,a.out,a.allow_subset,a.universe)
