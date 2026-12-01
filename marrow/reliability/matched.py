"""Measurement repeatability on the exact frozen Phase 9C physical support.
No image feature extraction, learned-model fitting, or outcome selection.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from marrow.data.xenium import XeniumReader

ROOT = Path(__file__).resolve().parents[2]
ENDPOINTS = ('MZB1', 'IRF4', 'SLAMF7', 'TNFRSF17')
KEY = ['grid_x', 'grid_y']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def log(s):
    print(s, flush=True)

def verify_lock(root=ROOT):
    lock = json.loads((root/'evidence/frozen_grid/lock.json').read_text())
    for name, expected in lock.items():
        if sha(root/name) != expected:
            raise ValueError(f'Frozen input checksum mismatch: {name}')
    return lock

def score(counts, ep):
    depth = counts.sum(axis=1, dtype=np.int64)
    y = np.log1p(1e4 * counts[:,ep] / np.maximum(depth[:,None],1))
    y[depth==0] = np.nan
    return depth, y

class FrozenSupport:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.lock = verify_lock(self.root)
        p = self.root/'evidence/frozen_grid'
        self.dev = json.loads((p/'phase9c_development.json').read_text())
        self.image = json.loads((p/'phase9c_image_features.json').read_text())
        self.universe = json.loads((self.root/'phase9_tiles/shared336.json').read_text())
        self.support = pd.read_csv(p/'support.csv.gz',dtype={'slide':str,'patient':str})
        s = self.support
        if len(self.universe)!=336 or len(set(self.universe))!=336 or not set(ENDPOINTS)<=set(self.universe):
            raise ValueError('Invalid frozen 336 gene universe')
        if self.dev['config']['scale_um']!=128 or tuple(self.dev['config']['endpoints'])!=ENDPOINTS:
            raise ValueError('Frozen endpoint/config mismatch')
        if self.dev['cache_audit_sha256']!=sha(p/'phase9c_image_features.json') or self.dev['universe_sha256']!=sha(self.root/'phase9_tiles/shared336.json'):
            raise ValueError('Source audit hash mismatch')
        if len(s)!=30832 or s.duplicated(['slide',*KEY,'endpoint']).any() or set(s.endpoint)!=set(ENDPOINTS):
            raise ValueError('Incorrect frozen regional support')
        if not np.isfinite(s[['grid_x','grid_y','depth']]).all().all() or (s.depth<0).any() or not np.equal(s.depth,np.floor(s.depth)).all() or not np.equal(s[KEY],np.floor(s[KEY])).all().all():
            raise ValueError('Invalid coordinates or transcript depths')
        if not (s.actual.isna()==s.depth.eq(0)).all() or not np.isfinite(s.actual.dropna()).all():
            raise ValueError('Missing measurement semantics violated')
        g=s.groupby(['slide',*KEY]);
        if not g.endpoint.nunique().eq(4).all() or not g.depth.nunique().eq(1).all() or not g.patient.nunique().eq(1).all():
            raise ValueError('Nonidentical support across endpoints')
        self.prov={x['slide']:x for x in self.dev['provenance']}
        self.im={x['slide']:x for x in self.image['entries']}
        if set(self.prov)!=set(self.im) or set(self.prov)!=set(s.slide) or len(self.prov)!=10:
            raise ValueError('Specimen support mismatch')
        if int(s.depth.eq(0).sum())!=112:
            raise ValueError('Missing target count mismatch')
        self.ep=[self.universe.index(e) for e in ENDPOINTS]
        log(f'[freeze] regions={len(s)//4} measured={(s.depth>0).sum()//4} missing={s.depth.eq(0).sum()//4} slides={len(self.prov)} genes={len(self.universe)} endpoints={len(ENDPOINTS)}')

    def for_slide(self, slide):
        s=self.support[self.support.slide.eq(slide)]
        p=self.prov[slide]; i=self.im[slide]
        if set(s.patient)!={p['patient']} or i['patient']!=p['patient']:
            raise ValueError('Specimen label mismatch')
        first=s[s.endpoint.eq(ENDPOINTS[0])].sort_values(KEY).reset_index(drop=True)
        grid=first[KEY].to_numpy(np.int64)
        expected=s.pivot(index=KEY,columns='endpoint',values='actual').reindex(columns=ENDPOINTS).loc[pd.MultiIndex.from_frame(first[KEY])].to_numpy(float)
        depth=first.depth.to_numpy(np.int64)
        if len(grid)!=p['eligible'] or int((depth>0).sum())!=p['measured'] or int((depth==0).sum())!=p['unmeasured']:
            raise ValueError('Support counts do not match source audit')
        return grid, depth, expected, p, i

class TranscriptPool:
    @staticmethod
    def aggregate(grid, xy, counts, origin, scale=128):
        grid=np.asarray(grid); xy=np.asarray(xy,float); origin=np.asarray(origin,float)
        if origin.shape!=(2,) or not np.isfinite(origin).all() or xy.shape!=(counts.shape[0],2) or not np.isfinite(xy).all():
            raise ValueError('Invalid coordinate calibration')
        lookup={tuple(g):i for i,g in enumerate(grid)}
        if len(lookup)!=len(grid): raise ValueError('Duplicate grid coordinates')
        loc=np.floor((xy-origin)/scale).astype(np.int64)
        ids=np.array([lookup.get(tuple(g),-1) for g in loc],dtype=np.int64)
        keep=ids>=0
        a=sparse.csr_matrix((np.ones(keep.sum(),dtype=np.int64),(ids[keep],np.flatnonzero(keep))),shape=(len(grid),len(xy)))
        v=(a @ counts.astype(np.int64)).toarray()
        return v, np.asarray(a.sum(axis=1)).ravel().astype(np.int64)

    def load(self, row, base, frozen):
        slide=row['slide']; grid,depth,expected,p,i=frozen.for_slide(slide)
        if str(row.get('patient'))!=p['patient'] or list(row.get('origin_um',[]))!=i['origin_um'] or float(row.get('pixel_um',0))!=i['pixel_um']:
            raise ValueError(f'{slide}: coordinate calibration or specimen label differs from Phase 9C')
        cp=base/row['cells']; mp=base/row['matrix']
        if sha(cp)!=p['cells_sha256'] or sha(mp)!=p['matrix_sha256']:
            raise ValueError(f'{slide}: matrix or coordinate file checksum differs from original run; use exact files')
        cells=pd.read_parquet(cp) if cp.suffix=='.parquet' else pd.read_csv(cp,dtype={'cell_id':str})
        counts,genes,ids=XeniumReader.matrix(mp)
        order=pd.Index(ids).get_indexer(cells.cell_id.astype(str))
        gene_order=pd.Index(genes).get_indexer(frozen.universe)
        if cells.cell_id.isna().any() or cells.cell_id.duplicated().any() or (order<0).any() or (gene_order<0).any():
            raise ValueError(f'{slide}: invalid barcode or gene linkage')
        log(f'[align] {slide}: source={counts.shape} coordinate_rows={len(cells)} frozen_genes={len(gene_order)}')
        xy=cells[['x_centroid','y_centroid']].to_numpy(float)
        pooled,n=self.aggregate(grid,xy,counts[order][:,gene_order],i['origin_um'])
        actual_depth,y=score(pooled,frozen.ep)
        if not np.array_equal(actual_depth,depth) or not np.allclose(y,expected,rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError(f'{slide}: exact target/depth reproduction failed')
        err=float(np.max(np.abs(y[np.isfinite(y)]-expected[np.isfinite(y)]))) if np.isfinite(y).any() else None
        log(f'[pool] {slide}: counts={pooled.shape} cells_in_support={n.sum()} measured={(depth>0).sum()} missing={(depth==0).sum()} max_target_error={err}')
        return grid,pooled,n,err

class SplitAudit:
    def __init__(self, repeats=10, seed=7, min_regions=3):
        if repeats!=10 or seed!=7 or min_regions!=3:
            raise ValueError('This frozen study uses 10 repeats, seed 7, minimum 3 regions')
        self.repeats=repeats; self.seed=seed; self.min_regions=min_regions

    def calculate(self, pooled, ep, slide_index):
        rows=[]; rng=np.random.default_rng(np.random.SeedSequence([self.seed,slide_index]))
        for rep in range(self.repeats):
            a=rng.binomial(pooled,0.5); b=pooled-a
            da,ya=score(a,ep); db,yb=score(b,ep)
            ok=(da>0)&(db>0)
            for j,e in enumerate(ENDPOINTS):
                x,y=ya[ok,j],yb[ok,j]
                rho=float(spearmanr(x,y).statistic) if len(x)>=self.min_regions and np.ptp(x)>0 and np.ptp(y)>0 else np.nan
                rows.append(dict(endpoint=e,repeat=rep,full_regions=len(pooled),full_measured=int((pooled.sum(1)>0).sum()),both_halves_measured=int(ok.sum()),split_spearman=rho,split_mae=float(np.mean(abs(x-y))) if len(x) else np.nan))
        return pd.DataFrame(rows)

    def run(self, manifest, out):
        manifest=Path(manifest); out=Path(out)
        if out.exists(): raise FileExistsError(f'Preserve prior run; choose new path: {out}')
        frozen=FrozenSupport(); entries=json.loads(manifest.read_text()); by={x['slide']:x for x in entries}
        if len(by)!=len(entries) or set(by)!=set(frozen.prov): raise ValueError('Manifest must contain exactly the original ten specimens')
        out.mkdir(parents=True); reps=[]; measures=[]; region=[]; verification=[]
        for i,slide in enumerate(sorted(by)):
            grid,pooled,n,err=TranscriptPool().load(by[slide],manifest.parent,frozen)
            patient=frozen.prov[slide]['patient']; d,y=score(pooled,frozen.ep)
            verification.append(dict(slide=slide,patient=patient,regions=len(grid),measured=int((d>0).sum()),missing=int((d==0).sum()),cells=int(n.sum()),max_target_error=err,matrix_sha256=frozen.prov[slide]['matrix_sha256'],cells_sha256=frozen.prov[slide]['cells_sha256']))
            result=self.calculate(pooled,frozen.ep,i); result.insert(0,'slide',slide); result.insert(1,'patient',patient); reps.append(result)
            for j,e in enumerate(ENDPOINTS):
                rr=result[result.endpoint.eq(e)]; obs=y[np.isfinite(y[:,j]),j]
                measures.append(dict(slide=slide,patient=patient,endpoint=e,regions=len(grid),measured=len(obs),missing=len(grid)-len(obs),median_depth=float(np.median(d[d>0])),detected_regions=int((pooled[:,frozen.ep[j]]>0).sum()),transcripts=int(pooled[:,frozen.ep[j]].sum()),observed_iqr=float(np.subtract(*np.quantile(obs,[.75,.25]))),valid_repeats=int(rr.split_spearman.notna().sum()),median_split_support=float(rr.both_halves_measured.median()),median_split_spearman=float(rr.split_spearman.median()),median_split_mae=float(rr.split_mae.median())))
                region.append(pd.DataFrame(dict(slide=slide,patient=patient,grid_x=grid[:,0],grid_y=grid[:,1],endpoint=e,depth=d,target_transcripts=pooled[:,frozen.ep[j]],actual=y[:,j])))
        v=pd.DataFrame(verification); m=pd.DataFrame(measures); r=pd.concat(reps,ignore_index=True); reg=pd.concat(region,ignore_index=True)
        if (v.regions.sum(),v.measured.sum(),v.missing.sum(),len(r),len(m))!=(7708,7680,28,400,40): raise ValueError('Unexpected output dimensions')
        v.to_csv(out/'target_verification.csv',index=False); r.to_csv(out/'split_repeats.csv',index=False); m.to_csv(out/'specimen_reliability.csv',index=False); reg.to_csv(out/'region_counts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        summary=m.groupby('endpoint').agg(specimens=('slide','nunique'),median_split_spearman=('median_split_spearman','median'),min_split_spearman=('median_split_spearman','min'),valid_specimens=('median_split_spearman','count'),median_split_mae=('median_split_mae','median'),median_depth=('median_depth','median')).reset_index(); summary['specimens_rho_ge_0_5']=summary.endpoint.map(m.assign(pass_gate=m.median_split_spearman.ge(.5)).groupby('endpoint').pass_gate.sum()); summary.to_csv(out/'endpoint_reliability.csv',index=False)
        spec=pd.read_csv(ROOT/'evidence/phase9d/specimen_metrics.csv'); atlas=spec.merge(m[['patient','endpoint','median_split_spearman','valid_repeats','median_split_mae','median_split_support']],on=['patient','endpoint'],validate='many_to_one'); atlas.to_csv(out/'matched_atlas.csv',index=False)
        (out/'audit.json').write_text(json.dumps(dict(manifest_sha256=sha(manifest),frozen_hashes=frozen.lock,repeats=self.repeats,seed=self.seed,min_regions=self.min_regions,scale_um=128,regions=7708,measured=7680,missing=28,scope='Conditional technical split-half repeatability of pooled counts on frozen image-selected support; not independent biological replication or a prediction ceiling; identities and registration provisional.',outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()}),indent=2)+'\n')
        log('[complete] 40 specimen-endpoint records, 400 split records, 320 joined prediction/reliability records'); log(summary.to_string(index=False))
