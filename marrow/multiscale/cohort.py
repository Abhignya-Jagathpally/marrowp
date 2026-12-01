"""Paired-assay data contract. Molecular targets are never image encoder inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from marrow.biology.screen.main import corr, score
from torch.nn import functional as F

from marrow.biology.screen.main import matrix, Neighborhood, sha
from marrow.common import write_json, log
from marrow.multiscale.programs import ProgramPanel

# Marker proxies, not a cell classifier. Exclude every original target gene.
MARKERS = {
    'plasma': ['CD38','XBP1','TNFRSF17','MZB1','SDC1','SLAMF7'],
    't': ['TRAC','CD3D','CD3E','TRBC1','TRBC2','CD2'],
    'nk': ['S1PR5','CD247','MATK','IL2RB','KLRB1','CD7'],
    'b': ['TCL1A','CD22','LTB','SPIB','BCL11A','CD24'],
    'granulocyte': ['CTSG','PRTN3','ELANE','AZU1','MPO'],
    'monocyte': ['S100A12','MNDA','FGR','CLEC7A','CD14','ITGAM'],
    'erythroid': ['GYPA','KLF1','CA1','HBM','CA2','RHCE'],
    'megakaryocyte': ['ITGA2B','ITGB3','PF4','PPBP','GP6','GP9'],
    'stromal': ['COL5A1','COL5A2','MYH11','ACTA2','SPP1','SPARC','ELN'],
}

class PairedManifest:
    def __init__(self, path, allow_provisional=False, allow_subset=False):
        self.path = Path(path).resolve()
        rows = json.loads(self.path.read_text())
        stages = json.loads((Path(__file__).parents[1]/'biology/screen/cohort.json').read_text())
        ids = [r['slide'] for r in rows]
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(stages):
            raise ValueError('Invalid original-cohort specimen IDs')
        if not allow_subset and set(ids) != set(stages):
            raise ValueError('Full 21-specimen cohort required; explicit subset for pilot only')
        self.rows = []
        for row in rows:
            r = dict(row); sid = r['slide']; r['stage'] = stages[sid]
            if not r.get('patient') or not r.get('identity_source') or not r.get('registration_reviewed') or not r.get('registration_source'):
                if not allow_provisional:
                    raise ValueError(f'{sid}: identity and registration documentation required; use explicit provisional development mode only')
            r['group'] = r.get('patient') or sid
            for key in ('matrix','cells','image'):
                p = (self.path.parent / r[key]).resolve()
                if not p.is_file(): raise FileNotFoundError(p)
                r[key] = str(p)
            if not np.isfinite(r['pixel_um']) or r['pixel_um'] <= 0 or len(r['origin_um']) != 2 or not np.isfinite(r['origin_um']).all():
                raise ValueError(f'{sid}: physical calibration invalid')
            self.rows.append(r)
        self.provisional = any(not (r.get('patient') and r.get('identity_source') and r.get('registration_reviewed') and r.get('registration_source')) for r in self.rows)
        if self.provisional and not allow_provisional: raise ValueError('Provisional manifest')
        log(f'[manifest] specimens={len(self.rows)} groups={len(set(r["group"] for r in self.rows))} provisional={self.provisional}')

class ImagePyramid:
    """Native DAPI crops at fixed physical scales; optional frozen ImageNet baseline."""
    def __init__(self, cfg, device):
        self.cfg=cfg; self.device=device; self.model=None; self.weights=None
        if cfg['encoder']=='resnet18':
            from torchvision.models import resnet18, ResNet18_Weights
            weights=ResNet18_Weights.IMAGENET1K_V1
            self.model=resnet18(weights=weights); self.model.fc=torch.nn.Identity(); self.model.eval().to(device)
            from urllib.parse import urlparse
            self.weights=str(Path(torch.hub.get_dir())/'checkpoints'/Path(urlparse(weights.url).path).name)
            if not Path(self.weights).is_file(): raise FileNotFoundError(self.weights)
            self.weights_sha=sha(self.weights)
            log(f'[encoder] {weights} weights_sha256={self.weights_sha}')
        elif cfg['encoder']!='texture': raise ValueError('Unknown image encoder')
        self.fovs=tuple(cfg['fov_um']); self.size=int(cfg['resize'])
        if len(self.fovs)!=3 or self.size<16: raise ValueError('Three physical image fields required')

    def extract(self, image, xy, pixel, origin):
        im=np.load(image,mmap_mode='r',allow_pickle=False)
        if im.ndim!=2: raise ValueError('Expected projected 2D DAPI image')
        px=np.rint((xy-np.asarray(origin))/pixel).astype(np.int64)
        radii=np.ceil(np.asarray(self.fovs)/(2*pixel)).astype(int)
        margin=max(radii)
        inside=(px[:,0]>=margin)&(px[:,1]>=margin)&(px[:,0]+margin<im.shape[1])&(px[:,1]+margin<im.shape[0])
        # Robust global intensity scaling from image pixels alone; avoid a background-only quantile.
        stride=max(1,int(np.ceil(max(im.shape)/1500)))
        sample=np.asarray(im[::stride,::stride],dtype=np.float32)
        if not np.isfinite(sample).all(): raise ValueError('Nonfinite image')
        pos=sample[sample>0]
        if len(pos)<100: raise ValueError('No usable positive DAPI signal')
        hi=float(np.quantile(pos,.995)); lo=float(np.quantile(pos,.01))
        if hi<=lo: lo=0.
        if hi<=lo: raise ValueError('Degenerate DAPI')
        texture=[]; embedding=[]
        for radius in radii:
            a=[]; e=[]
            for ids in np.array_split(np.flatnonzero(inside),max(1,int(np.ceil(inside.sum()/self.cfg['image_batch'])))):
                if not len(ids): continue
                patches=np.stack([np.asarray(im[y-radius:y+radius+1,x-radius:x+radius+1],dtype=np.float32) for x,y in px[ids]])
                x=torch.from_numpy(np.clip((patches-lo)/(hi-lo),0,1)).unsqueeze(1)
                x=F.interpolate(x,size=(self.size,self.size),mode='bilinear',align_corners=False,antialias=True)
                flat=x.flatten(1); dx=x[:,:,:,1:]-x[:,:,:,:-1]; dy=x[:,:,1:,:]-x[:,:,:-1,:]
                q=torch.quantile(flat,torch.tensor([.1,.25,.5,.75,.9]),dim=1).T
                a.append(torch.cat([flat.mean(1)[:,None],flat.std(1,unbiased=False)[:,None],q,(flat>.25).float().mean(1)[:,None],(flat>.5).float().mean(1)[:,None],dx.abs().flatten(1).mean(1)[:,None],dy.abs().flatten(1).mean(1)[:,None]],1).numpy())
                if self.model is not None:
                    with torch.inference_mode():
                        z=x.expand(-1,3,-1,-1).to(self.device)
                        mean=z.new_tensor([.485,.456,.406])[None,:,None,None]; sd=z.new_tensor([.229,.224,.225])[None,:,None,None]
                        e.append(self.model((z-mean)/sd).cpu().numpy())
            if not a: raise ValueError('No complete image patches')
            texture.append(np.concatenate(a)); embedding.append(np.concatenate(e) if e else np.empty((inside.sum(),0),np.float32))
        t=np.stack(texture,1); z=np.stack(embedding,1)
        log(f'[image] shape={im.shape} pixel_um={pixel} complete_patches={inside.sum()}/{len(xy)} texture={t.shape} embedding={z.shape} intensity=[{lo:.3g},{hi:.3g}]')
        return inside,t,z

class CohortBuilder:
    def __init__(self,cfg,device):
        self.cfg=cfg; self.panel=ProgramPanel(); self.encoder=ImagePyramid(cfg,device)
        original=json.loads((Path(__file__).parents[1]/'biology/screen/registry.json').read_text())['original']
        self.excluded=set().union(*map(set,original.values()))
        self.markers={k:[g for g in v if g in self.panel.genes and g not in self.excluded] for k,v in MARKERS.items()}
        if min(map(len,self.markers.values()))<2: raise ValueError('Marker proxy coverage too low')
        log(f'[controls] target-excluded marker groups={len(self.markers)} markers={sum(map(len,self.markers.values()))}')

    def slide(self,r):
        x,genes,ids=matrix(r['matrix']); index={g:i for i,g in enumerate(genes)}
        if set(self.panel.genes)-set(index): raise ValueError('Missing frozen genes')
        x=x[:,[index[g] for g in self.panel.genes]].tocsr(); depth=np.asarray(x.sum(1)).ravel()
        c=pd.read_parquet(r['cells']) if r['cells'].endswith('.parquet') else pd.read_csv(r['cells'],dtype={'cell_id':str})
        if c.cell_id.isna().any() or c.cell_id.duplicated().any() or len(c)!=len(ids): raise ValueError('Coordinate IDs invalid')
        order=pd.Index(c.cell_id).get_indexer(ids)
        if (order<0).any(): raise ValueError('Barcode mismatch')
        xy=c[['x_centroid','y_centroid']].to_numpy(float)[order]
        if not np.isfinite(xy).all(): raise ValueError('Invalid coordinates')
        keep=(depth>=60)&(np.diff(x.indptr)>=50) if self.cfg['support']=='original_qc' else np.ones(len(ids),bool)
        if self.cfg['support'] not in ('original_qc','all_cells'): raise ValueError('Unknown support')
        # Geometry is computed on all assay locations, not RNA-QC-selected cells.
        geo_tree=cKDTree(xy); full=xy.copy(); log(f'[input] {r["slide"]} matrix={x.shape} nnz={x.nnz} QC={keep.sum()}/{len(ids)}')
        x=x[keep]; ids=ids[keep]; xy=xy[keep]; depth=depth[keep]
        # Image bounds and complete target support precede random sampling. No target abundance selection.
        im=np.load(r['image'],mmap_mode='r',allow_pickle=False)
        all_px=(full-np.asarray(r['origin_um']))/r['pixel_um']; registered=((all_px[:,0]>=0)&(all_px[:,1]>=0)&(all_px[:,0]<im.shape[1])&(all_px[:,1]<im.shape[0])).mean()
        if registered<.95:raise ValueError(f'{r["slide"]}: only {registered:.3%} coordinates in image; inspect registration')
        log(f'[registration] {r["slide"]} inside_fraction={registered:.5f}; bounds are not proof of alignment')
        px=np.rint((xy-np.asarray(r['origin_um']))/r['pixel_um']).astype(int)
        margin=int(np.ceil(max(self.cfg['fov_um'])/(2*r['pixel_um'])))
        good=(depth>0)&(px[:,0]>=margin)&(px[:,1]>=margin)&(px[:,0]+margin<im.shape[1])&(px[:,1]+margin<im.shape[0])
        candidates=np.flatnonzero(good); rng=np.random.default_rng(np.random.SeedSequence([self.cfg['seed'],int(r['slide'][3:])]))
        if len(candidates)<3: raise ValueError('Insufficient paired support')
        centers=np.sort(rng.choice(candidates,min(len(candidates),self.cfg['center_cap']),replace=False))
        mask,t,z=self.encoder.extract(r['image'],xy[centers],r['pixel_um'],r['origin_um'])
        if not mask.all(): raise ValueError('Unexpected crop eligibility mismatch')
        numerator=(x@self.panel.matrix).toarray(); counts=[]; geom=[]; comp=[]; adjs=[]
        # Non-target denominator: remove all measured original target genes, not just the current program.
        safe_cols=[j for j,g in enumerate(self.panel.genes) if g not in self.excluded]
        safe_depth=np.asarray(x[:,safe_cols].sum(1)).ravel(); marker_counts=np.column_stack([np.asarray(x[:,[self.panel.genes.index(g) for g in v]].sum(1)).ravel() for v in self.markers.values()])
        # Absolute coordinate scale in microns is a diagnostic position control only.
        loc=(xy[centers]-np.asarray(r['origin_um']))/1000
        for rad in self.panel.scales:
            A=Neighborhood.adjacency(xy,centers,rad); adjs.append(A)
            d=np.asarray(A@depth).ravel(); n=A@numerator; counts.append(np.column_stack([n,d-n.sum(1)]))
            m=A@marker_counts; denom=np.asarray(A@safe_depth).ravel()
            comp.append(np.column_stack([np.log1p(np.divide(1e4*m,denom[:,None],out=np.zeros(m.shape,float),where=denom[:,None]>0)),denom==0]))
            g=geo_tree.query_ball_point(xy[centers],max(rad,6),return_length=True)
            geom.append(np.column_stack([loc,np.log1p(g)]))
            log(f'[pool] {r["slide"]} radius={rad} centers={len(centers)} neighbors={A.nnz} median_depth={np.median(d):.1f} zero_depth={(d==0).sum()}')
        counts=np.stack(counts,1); geom=np.stack(geom,1); comp=np.stack(comp,1)
        if (counts<0).any() or (counts.sum(-1)<=0).any(): raise ValueError('Invalid count partition')
        partition=np.column_stack([numerator,depth-numerator.sum(1)]); reliability=[]
        def expand(a):return np.column_stack([a[:,0]+a[:,1],a[:,:5]])
        for repeat in range(self.cfg.get('reliability_repeats',10)):
            a=rng.binomial(partition,.5);b=partition-a
            for rad,A in zip(self.panel.scales,adjs):
                pa,pb=A@a,A@b;va=score(expand(pa),pa.sum(1)[:,None]);vb=score(expand(pb),pb.sum(1)[:,None])
                for j,program in enumerate(('wnt_camdr',*self.panel.names)):
                    pr,sr,n=corr(va[:,j],vb[:,j]);reliability.append(dict(slide=r['slide'],stage=r['stage'],radius_um=rad,program=program,repeat=repeat,pearson=pr,spearman=sr,valid_centers=n))
        return dict(ids=ids[centers].astype(str),xy=xy[centers],counts=counts,texture=t.astype('float32'),embedding=z.astype('float32'),geometry=geom.astype('float32'),composition=comp.astype('float32')),dict(source_cells=len(full),qc_cells=int(keep.sum()),eligible_centers=len(candidates),centers=len(centers),inside_fraction=float(registered)),reliability

    def run(self,manifest,out,screen_audit=None):
        out=Path(out);out.mkdir(parents=True,exist_ok=False); records=[];reliability=[]
        locked=None
        if screen_audit:
            audit=json.loads(Path(screen_audit).read_text()); locked={x['slide']:x for x in audit['source']}
            if audit['registry_sha256']!=sha(Path(__file__).parents[1]/'biology/screen/registry.json'): raise ValueError('Screen registry mismatch')
        for r in manifest.rows:
            h={key:sha(r[key]) for key in ('matrix','cells','image')}
            if locked is not None and (r['slide'] not in locked or any(h[k]!=locked[r['slide']][k+'_sha256'] for k in ('matrix','cells'))): raise ValueError(f'{r["slide"]}: restored screen raw input mismatch')
            data,stats,rel=self.slide(r);reliability.extend(rel); path=out/(r['slide']+'.npz');np.savez_compressed(path,**data)
            records.append(dict(slide=r['slide'],group=r['group'],stage=r['stage'],file=path.name,sha256=sha(path),sources=h,**stats))
            log(f'[cache] {path.name} bytes={path.stat().st_size} counts={data["counts"].shape}')
        pd.DataFrame(reliability).to_csv(out/'reliability.csv',index=False)
        pd.DataFrame(reliability).groupby(['slide','stage','radius_um','program'],as_index=False).agg(median_pearson=('pearson','median'),median_spearman=('spearman','median'),valid_splits=('pearson','count')).to_csv(out/'reliability_summary.csv',index=False)
        write_json(out/'manifest.json',dict(scope='paired-assay development',provisional=manifest.provisional,config=self.cfg,registry_sha256=sha(Path(__file__).parents[1]/'biology/screen/registry.json'),weights_sha256=getattr(self.encoder,'weights_sha',None),source_manifest_sha256=sha(manifest.path),slides=records,marker_proxies=self.markers))
