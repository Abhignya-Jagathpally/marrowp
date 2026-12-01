"""Fixed-grid, segmentation-free DAPI study; run from repository root."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json
import numpy as np
import pandas as pd
import torch
import yaml
from scipy import sparse, ndimage as ndi
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from marrow.data.xenium import XeniumReader
from marrow.models.region_predictor import RegionPredictor
from marrow.common import digest, log, write_json

HERE=Path(__file__).resolve().parent

def manifest_rows(path):
    p=Path(path); rows=json.loads(p.read_text())
    if not rows or len({r['slide'] for r in rows})!=len(rows): raise ValueError('unique slides required')
    return p,rows

def ring(grid, x):
    lookup={tuple(g):i for i,g in enumerate(grid)}
    out=[]; degree=[]
    for a,b in grid:
        ids=[lookup[(a+i,b+j)] for i in (-1,0,1) for j in (-1,0,1) if (i or j) and (a+i,b+j) in lookup]
        degree.append(len(ids)); out.append(x[ids].mean(0) if ids else np.zeros(x.shape[1]))
    return np.asarray(out,np.float32),np.asarray(degree)

class FrozenEncoder:
    def __init__(self,weights):
        from torchvision.models import resnet18
        # Only the official ImageNet V1 weight file, validated against its published hash prefix.
        self.hash=digest(weights)
        if not self.hash.startswith('f37072fd'): raise ValueError('Expected official ResNet18 IMAGENET1K_V1 weights')
        self.model=resnet18(weights=None)
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        self.model.fc=torch.nn.Identity(); self.model.eval()
    @torch.inference_mode()
    def encode(self,tiles):
        z=torch.stack([torch.nn.functional.interpolate(torch.from_numpy(t)[None,None],size=(224,224),mode='bilinear',align_corners=False,antialias=True)[0] for t in tiles]).repeat(1,3,1,1)
        z=(z-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        return self.model(z).numpy()

class ImageGrid:
    def __init__(self,cfg,encoder): self.cfg=cfg; self.encoder=encoder
    def extract(self,image,pixel):
        c=self.cfg; scale=c['scale_um']; step=max(1,int(np.sqrt(image.size/200000)))
        lo,hi=np.quantile(np.asarray(image[::step,::step],float),[.01,.995])
        if not np.isfinite([lo,hi]).all() or hi<=lo: raise ValueError('degenerate slide normalization')
        # Physical grid anchored at the image origin. No RNA-derived eligibility.
        nx=int(np.floor(image.shape[1]*pixel/scale)); ny=int(np.floor(image.shape[0]*pixel/scale))
        grid=[]; basic=[]; texture=[]; embeddings=[]; batch=[]; excluded=0
        for y in range(ny):
            for x in range(nx):
                x0,x1=np.rint(np.array([x,x+1])*scale/pixel).astype(int); y0,y1=np.rint(np.array([y,y+1])*scale/pixel).astype(int)
                z=np.clip((np.asarray(image[y0:y1,x0:x1],np.float32)-lo)/(hi-lo),0,1).astype(np.float32)
                if min(z.shape)<8 or not np.isfinite(z).all(): raise ValueError('invalid image tile')
                frac=float(np.mean(z>c['signal_threshold']))
                if frac<c['min_signal_fraction']: excluded+=1; continue
                grid.append((x,y)); basic.append([frac,z.mean(),z.std(),*np.quantile(z,[.1,.5,.9])])
                grad=np.hypot(ndi.sobel(z,axis=0),ndi.sobel(z,axis=1))
                texture.append([grad.mean(),grad.std(),*[float(ndi.gaussian_laplace(z,sigma=max(.5,s/pixel)).std()) for s in (1,2,4,8)]])
                if self.encoder is not None:
                    batch.append(z)
                    if len(batch)==c['batch_size']: embeddings.extend(self.encoder.encode(batch)); batch=[]
        if batch: embeddings.extend(self.encoder.encode(batch))
        if not grid: raise ValueError('no signal-eligible tiles')
        grid=np.asarray(grid); basic=np.asarray(basic,np.float32); texture=np.asarray(texture,np.float32)
        emb=np.asarray(embeddings,np.float32) if self.encoder is not None else np.empty((len(grid),0),np.float32)
        ctx,degree=ring(grid,emb)
        result=dict(grid=grid,basic=basic,texture=texture,embedding=emb,context=ctx,degree=degree)
        if any(not np.isfinite(v).all() for v in result.values()): raise ValueError('nonfinite features')
        log(f'[image] shape={image.shape}, full_tiles={nx*ny}, excluded_low_signal={excluded}, eligible={len(grid)}, basic={basic.shape}, texture={texture.shape}, embedding={emb.shape}')
        return result,dict(full_tiles=nx*ny,excluded_low_signal=excluded,eligible=len(grid),normalization=[float(lo),float(hi)])

    def run(self,manifest,out):
        p,rows=manifest_rows(manifest); out=Path(out); out.mkdir(parents=True,exist_ok=False); entries=[]
        for row in rows:
            path=p.parent/row['image']; im=np.load(path,mmap_mode='r',allow_pickle=False); pixel=float(row['pixel_um']); origin=np.asarray(row['origin_um'],float)
            if im.ndim!=2 or not np.isfinite(pixel) or pixel<=0 or origin.shape!=(2,) or not np.isfinite(origin).all(): raise ValueError('invalid image calibration')
            slide=str(row['slide']); fname=f'{len(entries):03d}.npz'; data,stats=self.extract(im,pixel); np.savez_compressed(out/fname,**data)
            entries.append(dict(slide=slide,patient=str(row.get('patient','')),pixel_um=pixel,origin_um=origin.tolist(),shape=list(im.shape),image_sha256=digest(path),features=fname,features_sha256=digest(out/fname),**stats))
        write_json(out/'audit.json',dict(config=self.cfg,encoder_sha256=None if self.encoder is None else self.encoder.hash,torch_version=str(torch.__version__),encoder='resnet18 ImageNet1K V1' if self.encoder is not None else 'none',entries=entries,claim='image-only region support and features; no nuclei segmentation or molecular files read'))

class MolecularJoin:
    def __init__(self,cfg):
        self.cfg=cfg; self.universe=json.loads((HERE/'shared336.json').read_text())
        if len(set(self.universe))!=336 or not set(cfg['endpoints'])<=set(self.universe): raise ValueError('invalid frozen denominator')
    def pool(self,grid,xy,counts,genes,origin):
        idx={g:i for i,g in enumerate(genes)}
        if not set(self.universe)<=idx.keys(): raise ValueError('missing frozen panel genes')
        lookup={tuple(g):i for i,g in enumerate(grid)}; cellgrid=np.floor((xy-origin)/self.cfg['scale_um']).astype(int)
        ids=np.array([lookup.get(tuple(g),-1) for g in cellgrid]); ok=ids>=0
        a=sparse.csr_matrix((np.ones(ok.sum()),(ids[ok],np.flatnonzero(ok))),shape=(len(grid),len(xy)))
        n=np.asarray(a.sum(1)).ravel(); denom=np.asarray(a@np.asarray(counts[:,[idx[g] for g in self.universe]].sum(1)).ravel()).ravel()
        target=np.asarray((a@counts[:,[idx[g] for g in self.cfg['endpoints']]]).toarray(),float)
        y=np.log1p(1e4*target/np.maximum(denom[:,None],1)); y[denom==0]=np.nan
        nr,degree=ring(grid,n[:,None]); geom=np.column_stack([np.log1p(n),degree,np.log1p(nr[:,0])]); return y,denom,n,geom
    def load(self,manifest,cache):
        p,rows=manifest_rows(manifest); cache=Path(cache); audit=json.loads((cache/'audit.json').read_text()); by={r['slide']:r for r in rows}
        if audit['config']!=self.cfg or set(by)!={e['slide'] for e in audit['entries']}: raise ValueError('cache/manifest mismatch')
        result=[]; provenance=[]
        for e in audit['entries']:
            r=by[e['slide']]
            if not r.get('patient') or not r.get('registration_reviewed') or not r.get('coordinate_source'): raise ValueError('patient ID and existing registration review required; do not fabricate')
            if str(r['patient'])!=e['patient'] or float(r['pixel_um'])!=e['pixel_um'] or list(r['origin_um'])!=e['origin_um'] or digest(p.parent/r['image'])!=e['image_sha256']: raise ValueError('image provenance mismatch')
            f=cache/e['features']
            if digest(f)!=e['features_sha256']: raise ValueError('feature digest mismatch')
            with np.load(f,allow_pickle=False) as z: d={k:z[k] for k in z.files}
            # No feature extraction depends on this stage. Coordinates assign RNA to the image grid.
            cp=p.parent/r['cells']; mp=p.parent/r['matrix']; cells=pd.read_parquet(cp) if cp.suffix=='.parquet' else pd.read_csv(cp,dtype={'cell_id':str})
            counts,genes,barcodes=XeniumReader.matrix(mp); index=pd.Index(barcodes).get_indexer(cells.cell_id.astype(str))
            xy=cells[['x_centroid','y_centroid']].to_numpy(float)
            if cells.cell_id.isna().any() or cells.cell_id.duplicated().any() or (index<0).any() or not np.isfinite(xy).all(): raise ValueError('invalid cell linkage')
            y,depth,n,g=self.pool(d['grid'],xy,counts[index],genes,np.asarray(e['origin_um']))
            d.update(y=y,depth=depth,n=n,assay_geometry=g,slide=e['slide'],patient=e['patient']); result.append(d)
            provenance.append(dict(slide=e['slide'],patient=e['patient'],eligible=len(y),measured=int((depth>0).sum()),unmeasured=int((depth==0).sum()),matrix_sha256=digest(mp),cells_sha256=digest(cp)))
            log(f'[join] {e["slide"]}: image_tiles={len(y)}, measured={(depth>0).sum()}, missing={(depth==0).sum()}, cells_in_support={n.sum():.0f}, target_shape={y.shape}')
        return result,provenance

def feature_views(d):
    b=d['basic']; t=d['texture']; e=d['embedding']; g=d['assay_geometry']; context=d['context']; degree=d['degree'][:,None]
    # Context support count is available for every image-only view; no expression-derived features in those views.
    b=np.column_stack([b,degree]); views={'median':b,'image_signal':b,'image_texture':np.column_stack([b,t]),'assay_geometry':g,'assay_geometry_texture':np.column_stack([g,b,t])}
    if e.shape[1]: views.update(image_embedding=np.column_stack([b,t,e]),image_context=np.column_stack([b,t,e,context]),assay_geometry_embedding=np.column_stack([g,b,t,e]))
    return views

class Study:
    def __init__(self,cfg): self.cfg=cfg
    def run(self,manifest,cache,out):
        d,prov=MolecularJoin(self.cfg).load(manifest,cache); patients=np.array(sorted({r['patient'] for r in d})); folds=self.cfg['folds']
        if len(patients)<folds or len(patients)-int(np.ceil(len(patients)/folds))<3: raise ValueError('insufficient distinct development groups')
        if any(not np.isfinite(r['y']).any() for r in d): raise ValueError('slide has no molecular evaluation support')
        out=Path(out); out.mkdir(parents=True,exist_ok=False); parts=[]; splits=[]
        for fold,(tr,te) in enumerate(KFold(folds,shuffle=True,random_state=self.cfg['seed']).split(patients)):
            train=[r for r in d if r['patient'] in patients[tr]]; test=[r for r in d if r['patient'] in patients[te]]
            splits.append(dict(fold=fold,train=patients[tr].tolist(),test=patients[te].tolist()))
            ys=np.concatenate([r['y'] for r in train]); groups=np.concatenate([[r['patient']]*len(r['grid']) for r in train]); variants=feature_views(train[0]); log(f'[fold] {fold}: train_groups={len(tr)}, test_groups={len(te)}, train_tiles={len(ys)}')
            for name in variants:
                x=np.concatenate([feature_views(r)[name] for r in train]); models=[RegionPredictor(self.cfg,self.cfg['seed']).fit(x,ys[:,i],groups,name,True) for i in range(ys.shape[1])]
                for r in test:
                    v=feature_views(r)[name]; pred=np.column_stack([m.predict(v) for m in models]);
                    for i,endpoint in enumerate(self.cfg['endpoints']):
                        parts.append(pd.DataFrame(dict(patient=r['patient'],slide=r['slide'],fold=fold,grid_x=r['grid'][:,0],grid_y=r['grid'][:,1],variant=name,endpoint=endpoint,depth=r['depth'],actual=r['y'][:,i],predicted=pred[:,i])))
        frame=pd.concat(parts,ignore_index=True); frame.to_csv(out/'oof_predictions.csv.gz',index=False,compression='gzip'); q=frame.dropna(subset=['actual']).copy(); keys=['slide','grid_x','grid_y','endpoint'];
        if frame.duplicated(keys+['variant']).any() or q.groupby(keys).variant.nunique().ne(frame.variant.nunique()).any(): raise ValueError('nonidentical evaluation support')
        q['error']=abs(q.actual-q.predicted)
        rows=[]
        for key,g in q.groupby(['patient','endpoint','variant']):
            rho=spearmanr(g.actual,g.predicted).statistic if len(g)>2 and g.actual.nunique()>1 and g.predicted.nunique()>1 else np.nan
            rows.append(dict(patient=key[0],endpoint=key[1],variant=key[2],n=len(g),mae=g.error.mean(),spearman=rho))
        m=pd.DataFrame(rows); m.to_csv(out/'patient_metrics.csv',index=False); m.groupby(['endpoint','variant']).agg(patients=('patient','nunique'),mean_mae=('mae','mean'),median_spearman=('spearman','median')).to_csv(out/'summary.csv')
        p=m.pivot(index=['patient','endpoint'],columns='variant',values='mae'); contrasts={}
        for a,b in [('median','image_signal'),('image_signal','image_texture'),('image_texture','image_embedding'),('image_embedding','image_context'),('assay_geometry','assay_geometry_texture'),('assay_geometry_texture','assay_geometry_embedding')]:
            if a in p and b in p: contrasts[a+'__minus__'+b]=p[a]-p[b]
        pd.DataFrame(contrasts,index=p.index).to_csv(out/'paired_gains.csv'); write_json(out/'audit.json',dict(config=self.cfg,folds=splits,cache_audit_sha256=digest(Path(cache)/'audit.json'),universe_sha256=digest(HERE/'shared336.json'),provenance=prov,predictions_sha256=digest(out/'oof_predictions.csv.gz'),claim='exploratory grouped development evaluation, no confirmatory p-values; assay_geometry not image-only'))
        log(f'[complete] predictions={len(frame)}, measured={len(q)}, patient_metrics={len(m)}')

def main():
    a=argparse.ArgumentParser(); a.add_argument('mode',choices=['weights','extract','evaluate']); a.add_argument('--config',default=str(HERE/'config.yaml')); a.add_argument('--manifest'); a.add_argument('--out',required=True); a.add_argument('--cache'); a.add_argument('--weights'); a.add_argument('--texture-only',action='store_true'); z=a.parse_args(); c=yaml.safe_load(Path(z.config).read_text()); torch.set_num_threads(c['cpu_threads'])
    if z.mode=='weights':
        from torchvision.models import ResNet18_Weights
        out=Path(z.out); out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists(): raise FileExistsError(out)
        torch.hub.download_url_to_file(ResNet18_Weights.IMAGENET1K_V1.url,str(out),hash_prefix='f37072fd'); log(f'[weights] sha256={digest(out)}'); return
    if not z.manifest: a.error('--manifest required')
    if z.mode=='extract':
        if not z.weights and not z.texture_only: a.error('--weights required unless --texture-only explicitly selected')
        ImageGrid(c,None if z.texture_only else FrozenEncoder(z.weights)).run(z.manifest,z.out)
    else:
        if not z.cache: a.error('--cache required')
        Study(c).run(z.manifest,z.cache,z.out)

if __name__=='__main__': main()
