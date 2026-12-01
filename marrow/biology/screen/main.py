"""Proposal-aligned fixed-program measurement screen; no image fit or clinical inference."""
import argparse, hashlib, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

ROOT=Path(__file__).resolve().parent

def log(x): print(x,flush=True)
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def matrix(path):
    with h5py.File(path,'r') as f:
        m=f['matrix']; genes=m['features/name'].asstr()[:]; ids=m['barcodes'].asstr()[:]
        x=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=tuple(m['shape'][:])).T.tocsr()
        if 'feature_type' in m['features']:
            keep=m['features/feature_type'].asstr()[:]=='Gene Expression'; x=x[:,keep];genes=genes[keep]
    if len(set(ids))!=len(ids) or len(set(genes))!=len(genes) or not np.isfinite(x.data).all() or (x.data<0).any() or not np.equal(x.data,np.floor(x.data)).all(): raise ValueError('Invalid matrix identifiers/counts')
    x=x.astype(np.int64);x.sum_duplicates();x.eliminate_zeros();return x,genes,ids

def score(a,t):
    return np.log1p(np.divide(1e4*a,t,out=np.full(a.shape,np.nan,dtype=float),where=t>0))

def corr(a,b):
    good=np.isfinite(a)&np.isfinite(b); a=a[good]; b=b[good]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0: return np.nan,np.nan,int(len(a))
    return float(pearsonr(a,b).statistic),float(spearmanr(a,b).statistic),int(len(a))

class Registry:
    def __init__(self,path=ROOT/'registry.json'):
        self.path=Path(path);r=read(path);self.genes=r['denominator'];self.programs=r['programs']; self.original=r['original']; self.missing=r['missing']
        if len(self.genes)!=5001 or len(set(self.genes))!=5001: raise ValueError('Expected exact full panel')
        for p,g in self.original.items():
            if self.programs[p]!=[x for x in g if x in self.genes] or self.missing[p]!=[x for x in g if x not in self.genes]: raise ValueError('Registry inconsistency')
        self.union=sorted(set().union(*map(set,self.programs.values())))
        self.names=list(self.programs); self.W=np.asarray([[int(g in self.programs[p]) for p in self.names] for g in self.union],dtype=np.int64)

class Neighborhood:
    @staticmethod
    def adjacency(xy,centers,radius):
        if radius==0: return sparse.csr_matrix((np.ones(len(centers),dtype=np.int64),(np.arange(len(centers)),centers)),shape=(len(centers),len(xy)))
        tree=cKDTree(xy); blocks=[]
        for lo in range(0,len(centers),2048):
            neigh=tree.query_ball_point(xy[centers[lo:lo+2048]],radius); n=np.array([len(a) for a in neigh]); cols=np.concatenate(neigh).astype(np.int64); rows=np.repeat(np.arange(len(n)),n)
            blocks.append(sparse.csr_matrix((np.ones(len(cols),dtype=np.int64),(rows,cols)),shape=(len(n),len(xy))))
        return sparse.vstack(blocks,format='csr')

class Screen:
    def __init__(self,registry,repeats=10,seed=7,cap=30000):
        self.reg=registry;self.repeats=repeats;self.seed=seed;self.cap=cap
        if repeats<2 or cap<3: raise ValueError('Invalid screen settings')
    def slide(self,row,base,stage,out):
        sid=row['slide'];mp=base/row['matrix'];cp=base/row['cells'];x,genes,ids=matrix(mp); idx={g:i for i,g in enumerate(genes)}
        if not set(self.reg.genes)<=set(idx): raise ValueError(f'{sid}: frozen denominator genes missing')
        c=pd.read_parquet(cp) if str(cp).endswith(('.parquet','.parquet.gz')) else pd.read_csv(cp,dtype={'cell_id':str})
        if c.cell_id.isna().any() or c.cell_id.duplicated().any(): raise ValueError('Invalid coordinate IDs')
        order=pd.Index(c.cell_id.astype(str)).get_indexer(ids)
        if (order<0).any() or len(c)!=len(ids): raise ValueError(f'{sid}: barcode sets differ')
        xy=c[['x_centroid','y_centroid']].to_numpy(float)[order]
        if not np.isfinite(xy).all(): raise ValueError('Nonfinite coordinates')
        x=x[:,[idx[g] for g in self.reg.genes]].tocsr(); depth=np.asarray(x.sum(1)).ravel(); ng=np.diff(x.indptr)
        union=x[:,[self.reg.genes.index(g) for g in self.reg.union]].toarray(); rest=depth-union.sum(1)
        if (rest<0).any(): raise ValueError('Count partition failure')
        log(f'[input] {sid} {stage}: matrix={x.shape}, nnz={x.nnz}, matched={len(ids)}, median_depth={np.median(depth):.1f}, QC_pass={((depth>=60)&(ng>=50)).sum()}')
        det=[dict(slide=sid,stage=stage,gene=g,cells=len(ids),detected_cells=int((union[:,i]>0).sum()),transcripts=int(union[:,i].sum())) for i,g in enumerate(self.reg.union)]
        results=[]; reps=[]
        # Original QC primary, full segmented population sensitivity; retain all neighbors before center subsampling.
        for mode,keep in [('original_qc',(depth>=60)&(ng>=50)),('all_cells',np.ones(len(ids),bool))]:
            n=int(keep.sum()); log(f'[support] {sid} {mode}: {n}/{len(ids)}')
            if n<3: raise ValueError(f'{sid}: insufficient {mode} support; review, do not silently drop')
            z=union[keep];other=rest[keep];d=depth[keep];pts=xy[keep];barcodes=ids[keep]
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,int(sid[3:]),int(mode=='all_cells')]))
            centers=np.sort(rng.choice(n,min(n,self.cap),replace=False)); adjs={r:Neighborhood.adjacency(pts,centers,r) for r in (0,30)}
            # One transcript split per cell/gene per repetition, shared across overlapping neighborhoods and programs.
            split={r:[] for r in adjs}; full={}
            for rad,A in adjs.items():
                cnt=(A@z)@self.reg.W; total=np.asarray(A@d).ravel(); vals=score(cnt,total[:,None]); full[rad]=(cnt,total,vals)
                log(f'[neighborhood] {sid} {mode} radius={rad}: centers={len(centers)} edges={A.nnz} median_neighbors={np.median(np.diff(A.indptr)):.1f} median_depth={np.median(total):.1f}')
            for rep in range(self.repeats):
                a=rng.binomial(z,.5); b=z-a; o=rng.binomial(other,.5); da=a.sum(1)+o; db=d-da
                for rad,A in adjs.items():
                    ta=np.asarray(A@da).ravel();tb=np.asarray(A@db).ravel(); ca=(A@a)@self.reg.W;cb=(A@b)@self.reg.W
                    va=score(ca,ta[:,None]);vb=score(cb,tb[:,None]); rowmetrics=[]
                    for j,p in enumerate(self.reg.names):
                        pr,sr,k=corr(va[:,j],vb[:,j]); rr=dict(slide=sid,stage=stage,support=mode,radius_um=rad,program=p,repeat=rep,pearson=pr,spearman=sr,valid_centers=k);reps.append(rr);rowmetrics.append(rr)
                    split[rad].extend(rowmetrics)
            for rad,(cnt,total,vals) in full.items():
                output=pd.DataFrame({'cell_id':barcodes[centers],'x_um':pts[centers,0],'y_um':pts[centers,1],'total':total,'n_neighbors':np.diff(adjs[rad].indptr)})
                for j,p in enumerate(self.reg.names):
                    q=[r for r in split[rad] if r['program']==p]; valid=total>0
                    results.append(dict(slide=sid,stage=stage,support=mode,radius_um=rad,program=p,centers=len(centers),source_cells=n,measured_centers=int(valid.sum()),positive_centers=int((cnt[:,j]>0).sum()),median_depth=float(np.median(total)),valid_pearson_splits=sum(np.isfinite(r['pearson']) for r in q),median_split_pearson=pd.Series([r['pearson'] for r in q]).median(),median_split_spearman=pd.Series([r['spearman'] for r in q]).median()))
                    output[p+'_count']=cnt[:,j];output[p+'_score']=vals[:,j]
                output.to_csv(out/f'{sid}_{mode}_{rad}um.csv.gz',index=False,compression='gzip')
        return results,reps,det,dict(slide=sid,stage=stage,patient=row.get('patient'),matrix_sha256=sha(mp),cells_sha256=sha(cp))
    def run(self,manifest,out,allow_subset=False):
        manifest=Path(manifest);out=Path(out);out.mkdir(parents=True,exist_ok=False); rows=read(manifest); stages=read(ROOT/'cohort.json');ids=[r['slide'] for r in rows]
        if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(stages) or (not allow_subset and set(ids)!=set(stages)): raise ValueError('Require 21 original GEO specimens; subset only for explicit smoke run')
        results=[];reps=[];det=[];prov=[]
        for row in rows:
            a,b,c,d=self.slide(row,manifest.parent,stages[row['slide']],out);results+=a;reps+=b;det+=c;prov.append(d)
        df=pd.DataFrame(results);df.to_csv(out/'specimen_reliability.csv',index=False);pd.DataFrame(reps).to_csv(out/'split_repeats.csv',index=False);pd.DataFrame(det).to_csv(out/'gene_detection.csv',index=False)
        for key,g in df.groupby(['support','radius_um','program']): log(f'[summary] {key}: specimens={len(g)} valid={g.median_split_pearson.count()} median_Pearson={g.median_split_pearson.median():.4f}')
        df.groupby(['support','radius_um','program'],as_index=False).agg(specimens=('slide','nunique'),valid_specimens=('median_split_pearson','count'),median_pearson=('median_split_pearson','median'),median_spearman=('median_split_spearman','median')).to_csv(out/'summary.csv',index=False)
        (out/'audit.json').write_text(json.dumps(dict(registry_sha256=sha(self.reg.path),manifest_sha256=sha(manifest),repeats=self.repeats,seed=self.seed,center_cap=self.cap,source=prov,patient_identity_verified=False,scope='measurement only; raw split correlations, not Spearman-Brown or predictive ceiling'),indent=2)+'\n')
        log(f'[export] specimens={len(ids)} summaries={len(df)} repetitions={len(reps)} gene_rows={len(det)}')

def prepare(sources,out,raw_roots=(),download_dir=None):
    rows={};expected=read(ROOT/'cohort.json')
    for path in map(Path,sources):
        for r in read(path):
            sid=r.get('slide',r.get('sample',r.get('accession')))
            if sid not in expected: continue
            m=r.get('matrix',r.get('h5')); c=r.get('cells')
            if not m or not c: continue
            m=(path.parent/m).resolve();c=(path.parent/c).resolve()
            if m.is_file() and c.is_file(): rows[sid]={'slide':sid,'matrix':str(m),'cells':str(c),'patient':None,'stage':expected[sid]}
    from urllib.request import urlopen
    import shutil
    for entry in read(ROOT/'sources.json')['samples']:
        sid=entry['slide']
        if sid in rows: continue
        files={}
        for k in ('matrix','cells'):
            url=entry[k];name=url.rsplit('/',1)[1]
            matches=sorted({p.resolve() for r in raw_roots for p in Path(r).rglob(name) if p.is_file()})
            if len(matches)>1: raise ValueError(f'{sid}: ambiguous cached {k}; supply explicit manifest')
            if matches: files[k]=str(matches[0]);continue
            if download_dir:
                dest=Path(download_dir).resolve()/sid/name;dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    part=dest.with_suffix(dest.suffix+'.part'); log(f'[download] {url} -> {dest}')
                    with urlopen(url,timeout=90) as resp,part.open('wb') as f:
                        size=resp.headers.get('Content-Length');shutil.copyfileobj(resp,f,length=1024*1024)
                    if size is not None and part.stat().st_size!=int(size): raise IOError(f'Truncated download: {part}')
                    part.replace(dest)
                files[k]=str(dest);log(f'[cache] {dest.name}: bytes={dest.stat().st_size} sha256={sha(dest)}')
        if len(files)==2: rows[sid]={'slide':sid,**files,'patient':None,'stage':expected[sid]}
    missing=sorted(set(expected)-set(rows));log(f'[prepare] local specimens={len(rows)}/21; missing={missing}');Path(out).write_text(json.dumps([rows[k] for k in sorted(rows)],indent=2)+'\n')
    if missing: log('[prepare] incomplete manifest; retrieve missing matrices/cells from original repository raw cache or GEO before full run')

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True);a=s.add_parser('prepare');a.add_argument('--sources',nargs='*',default=[]);a.add_argument('--raw-root',nargs='*',default=[]);a.add_argument('--download-missing-to');a.add_argument('--out',required=True);b=s.add_parser('screen');b.add_argument('--manifest',required=True);b.add_argument('--out',required=True);b.add_argument('--allow-subset',action='store_true');b.add_argument('--repeats',type=int,default=10);b.add_argument('--center-cap',type=int,default=30000);q=p.parse_args()
    if q.cmd=='prepare': prepare(q.sources,q.out,q.raw_root,q.download_missing_to)
    else: Screen(Registry(),q.repeats,cap=q.center_cap).run(q.manifest,q.out,q.allow_subset)
if __name__=='__main__':main()
