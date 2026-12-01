"""Matched development study for diffusion-wavelet residual fields.

All fitting is outer-group restricted. The field consists of sampled anchors, not all cells.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

from marrow.common import digest, log, seed_all, write_json
from marrow.multiscale.human import NAMES, SCALES
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.shells import ShellSimplex
from marrow.multiscale.validation import patient_metrics
from marrow.geometric.graph import TissueGraph
from marrow.geometric.design import CrossFit, FoldDesign, WeightedRidge, balanced_weights, StableScaler
from marrow.geometric.field import FieldVelocity, GaussianField, CountField


POINT_MODELS=('constant','geometry:local','geometry:wavelet','geometry:wavelet+image','control:local','control:wavelet','residual:local','residual:wavelet','residual:wavelet_full','residual:lowpass','residual:permuted')
FIELD_MODELS=('control:field','combined:iid','combined:field','combined:flowmatch','combined:gaussian','control:count','combined:count')


class SpatialPairs:
    def __init__(self, xy, seed, limit=1024):
        pairs=cKDTree(xy).query_pairs(256.,output_type='ndarray')
        d=np.linalg.norm(xy[pairs[:,0]]-xy[pairs[:,1]],axis=1)
        rng=np.random.default_rng(seed);self.bands=[]
        for lo,hi in [(0,30),(30,64),(64,128),(128,256)]:
            ix=np.flatnonzero((d>lo)&(d<=hi)); ix=rng.choice(ix,min(len(ix),limit),replace=False)
            self.bands.append((lo,hi,pairs[ix]))

    def scores(self,actual,draws):
        # Variogram score for primary endpoint. Uniform weights within each physical band.
        a=actual[:,1,0]; b=draws[:,:,1,0]
        for lo,hi,pair in self.bands:
            if not len(pair):
                yield dict(lo_um=lo,hi_um=hi,pairs=0,variogram=np.nan,observed_increment=np.nan,predicted_increment=np.nan);continue
            i,j=pair.T; obs=np.sqrt(np.abs(a[i]-a[j]));pred=np.sqrt(np.abs(b[:,i]-b[:,j])).mean(0)
            yield dict(lo_um=lo,hi_um=hi,pairs=len(i),variogram=float(np.mean((obs-pred)**2)),observed_increment=float(obs.mean()),predicted_increment=float(pred.mean()))


class Reporter:
    def __init__(self,out,cache,graphs,cfg):
        self.out=Path(out);self.cache=cache;self.metrics=[];self.spatial=[];self.index=[]
        self.raw=self.out/'draws';self.raw.mkdir();self.cfg=cfg
        self.pairs={sid:SpatialPairs(cache.data['xy'][ix],cfg['seed']+i,cfg['pair_cap']) for i,(sid,(ix,g)) in enumerate(graphs.items())}
        self.actual=ProgramPanel.with_union(cache.y)

    def write(self,fold,model,ix,draws,seconds,nfe,mass=None):
        cache=self.cache;sid=str(cache.slide[ix[0]]); group=str(cache.group[ix[0]])
        if len(set(cache.slide[ix]))!=1 or draws.shape[1:]!=(len(ix),3,6) or not np.isfinite(draws).all():raise ValueError('Invalid common-support draw export')
        observed=self.actual[ix];point=np.median(draws,axis=0)
        for row in patient_metrics(observed,draws,cache.slide[ix],NAMES,SCALES):
            row.pop('patient');s=SCALES.index(row['radius_um']);p=NAMES.index(row['program']);a=observed[:,s,p];b=point[:,s,p]
            row.update(fold=fold,model=model,slide=sid,group=group,stage=str(cache.stage[ix[0]]),seconds=seconds,nfe_per_draw=nfe,centered_mae=float(np.abs((a-np.median(a))-(b-np.median(b))).mean()),centered_baseline_mae=float(np.abs(a-np.median(a)).mean()))
            self.metrics.append(row)
        for row in self.pairs[sid].scores(observed,draws):self.spatial.append(dict(fold=fold,model=model,slide=sid,group=group,**row))
        name=f'{fold}_{model.replace(":","_").replace("+","_")}_{sid}.npz';p=self.raw/name
        payload=dict(ids=cache.data['ids'][ix],xy=cache.data['xy'][ix],counts=cache.data['counts'][ix],actual=observed.astype('float32'),draws=draws.astype('float32'))
        if mass is not None:payload['mass']=mass.astype('float32')
        np.savez_compressed(p,**payload)
        self.index.append(dict(file=name,fold=fold,model=model,slide=sid,rows=len(ix),bytes=p.stat().st_size,sha256=digest(p)))
        log(f'[evaluate] fold={fold} model={model} slide={sid} draws={draws.shape} seconds={seconds:.3f} nfe={nfe}')

    def finish(self):
        frame=pd.DataFrame(self.metrics);frame.to_csv(self.out/'metrics.csv',index=False)
        spatial=pd.DataFrame(self.spatial);spatial.to_csv(self.out/'variogram.csv',index=False)
        primary=frame.query('radius_um==30 and program=="wnt_camdr"').copy();primary.to_csv(self.out/'primary.csv',index=False)
        primary.groupby('model',as_index=False).agg(specimens=('slide','nunique'),median_pearson=('pearson','median'),mean_mae=('mae','mean'),mean_crps=('crps','mean'),mean_coverage=('coverage90','mean'),mean_width=('interval_width','mean'),mean_centered_mae=('centered_mae','mean')).to_csv(self.out/'summary.csv',index=False)
        contrasts=[('geometry:wavelet','geometry:local'),('geometry:wavelet+image','geometry:wavelet'),('control:wavelet','control:local'),('residual:local','control:wavelet'),('residual:wavelet','control:wavelet'),('residual:wavelet','residual:local'),('residual:wavelet_full','residual:wavelet'),('residual:wavelet','residual:lowpass'),('residual:wavelet','residual:permuted'),('combined:field','control:field'),('combined:field','combined:iid'),('combined:field','combined:flowmatch'),('combined:field','combined:gaussian'),('combined:count','control:count')] 
        paired=[]
        for candidate,reference in contrasts:
            a=primary[primary.model==candidate].set_index('slide');b=primary[primary.model==reference].set_index('slide')
            if not len(a) or not len(b):continue
            if set(a.index)!=set(b.index):raise ValueError('Mismatched specimen support')
            for sid in sorted(a.index):
                x=a.loc[sid];y=b.loc[sid]
                paired.append(dict(candidate=candidate,reference=reference,slide=sid,group=x.group,pearson_gain=x.pearson-y.pearson,mae_gain=y.mae-x.mae,crps_gain=y.crps-x.crps))
        pd.DataFrame(paired,columns=['candidate','reference','slide','group','pearson_gain','mae_gain','crps_gain']).to_csv(self.out/'contrasts.csv',index=False)
        write_json(self.out/'prediction_index.json',self.index)
        return len(frame),len(self.index)


class GeometricStudy:
    def __init__(self,cfg,device='cpu'):
        self.cfg=cfg;self.device=torch.device(device);self.simplex=ShellSimplex();self.graphs={}

    def folds(self,cache,prior):
        if prior is None:
            yield from GroupKFold(self.cfg['folds']).split(cache.group,groups=cache.group);return
        audit=json.loads(Path(prior).read_text())
        if digest(cache.path/'manifest.json')!=audit['cache_sha256']:raise ValueError('Previous cache differs from frozen study')
        seen=[]
        for f in audit['folds']:
            tr=np.flatnonzero(np.isin(cache.group,f['train']));te=np.flatnonzero(np.isin(cache.group,f['test']))
            if set(cache.group[tr])&set(cache.group[te]) or len(tr)+len(te)!=len(cache.group) or set(cache.slide[te])!=set(f['test_slides']):raise ValueError('Prior fold mismatch')
            seen.extend(te.tolist());yield tr,te
        if sorted(seen)!=list(range(len(cache.group))):raise ValueError('Prior test support not exhaustive')

    def run(self,cache,out,prior=None):
        cfg=self.cfg;torch.set_num_threads(cfg['threads']);seed_all(cfg['seed']);out=Path(out);out.mkdir(parents=True,exist_ok=False)
        (out/'checkpoints').mkdir();p=cache.group
        for sid in sorted(set(cache.slide)):
            ix=np.flatnonzero(cache.slide==sid)
            if len(set(p[ix]))!=1:raise ValueError('Multiple groups per slide')
            graph=TissueGraph.build(cache.data['xy'][ix],cfg['radius_um'],cfg['neighbors']);self.graphs[sid]=(ix,graph)
            log(f'[graph] {sid} {graph.diagnostics}')
        pd.DataFrame([dict(slide=sid,**g.diagnostics) for sid,(_,g) in self.graphs.items()]).to_csv(out/'graph.csv',index=False)
        latent=self.simplex.encode(torch.as_tensor(cache.data['counts'])).numpy();report=Reporter(out,cache,self.graphs,cfg);fold_records=[]
        models=cfg.get('models',list(POINT_MODELS+FIELD_MODELS))
        if len(set(models))!=len(models) or set(models)-set(POINT_MODELS+FIELD_MODELS):raise ValueError('Unknown or duplicate models')
        for fold,(tr,te) in enumerate(self.folds(cache,prior)):
            if set(p[tr])&set(p[te]):raise ValueError('Outer leakage')
            seed_all(cfg['seed']+fold);w=balanced_weights(p[tr]);fold_records.append(dict(fold=fold,train=sorted(set(p[tr])),test=sorted(set(p[te]))));log(f'[fold] {fold} train_groups={len(set(p[tr]))} test_groups={len(set(p[te]))} rows={len(tr)}/{len(te)}')
            design=FoldDesign(cache,self.graphs,tr,cfg['pca_components'],cfg['seed']+fold).views
            cf=CrossFit(cfg['ridge_alpha'],cfg['inner_folds']); alpha=cfg['ridge_alpha']
            x=design['control_wavelet'];btr,bte,_=cf.run(x,latent,p,tr,te);res=(latent[tr]-btr).astype('float32')
            log(f'[crossfit] control={x.shape} latent={latent.shape} train_residual_std={res.std():.5f}')
            features={};resid={}
            for mode in ('local','wavelet','lowpass'):
                i=design['image_'+mode];itr,ite,_=cf.run(x,i,p,tr,te);features[mode]=(i[tr]-itr,i[te]-ite)
                sc=StableScaler().fit(features[mode][0],sample_weight=w);features[mode]=tuple(sc.transform(a).astype('float32') for a in features[mode])
                fit=WeightedRidge(cfg['residual_alpha']).fit(features[mode][0],res,p[tr]);resid[mode]=fit.predict(features[mode][1]).astype('float32')
                log(f'[image residual] {mode} train={features[mode][0].shape} test={features[mode][1].shape} correction_sd={resid[mode].std():.5f}')
            pos={v:i for i,v in enumerate(te)}
            def emit(label,z,seconds=0.,nfe=0):
                for sid,(ix,g) in self.graphs.items():
                    if ix[0] not in pos:continue
                    j=np.array([pos[v] for v in ix]);raw=torch.as_tensor(z[:,j],dtype=torch.float32);mass=self.simplex.mass(raw).numpy();draw=ProgramPanel.with_union(self.simplex.scores(torch.as_tensor(mass)).numpy());report.write(fold,label,ix,draw,seconds,nfe,mass)
            def reg(view):return WeightedRidge(alpha).fit(design[view][tr],latent[tr],p[tr]).predict(design[view][te]).astype('float32')
            points={};shrink=cfg['shrinkage']
            if 'constant' in models:
                # Actual endpoint-wise training median, not a latent median; no simplex-coherence claim.
                a=report.actual[tr].reshape(len(tr),-1);o=np.argsort(a,axis=0);cs=np.cumsum(w[o],axis=0);med=np.take_along_axis(a,o,axis=0)[(cs>=w.sum()/2).argmax(0),np.arange(a.shape[1])].reshape(3,6)
                for sid,(ix,g) in self.graphs.items():
                    if ix[0] in pos:report.write(fold,'constant',ix,np.broadcast_to(med,(2,len(ix),3,6)).copy(),0,0)
            for name in models:
                if name=='constant' or name in FIELD_MODELS:continue
                if name=='geometry:local':z=reg('geometry_local')
                elif name=='geometry:wavelet':z=reg('geometry_wavelet')
                elif name=='geometry:wavelet+image':
                    gx=design['geometry_wavelet']; gi=design['image_wavelet'];gt,ge,_=cf.run(gx,latent,p,tr,te);it,ie,_=cf.run(gx,gi,p,tr,te);z=ge+shrink*WeightedRidge(cfg['residual_alpha']).fit(gi[tr]-it,latent[tr]-gt,p[tr]).predict(gi[te]-ie)
                elif name=='control:local':z=reg('control_local')
                elif name=='control:wavelet':z=bte
                elif name=='residual:permuted':
                    # Fixed within-slide row permutation; a crude localization control, not a formal null.
                    q=resid['wavelet'].copy();rng=np.random.default_rng(cfg['seed']+fold)
                    for sid,(ix,g) in self.graphs.items():
                        if ix[0] in pos:
                            j=np.array([pos[v] for v in ix]);q[j]=q[rng.permutation(j)]
                    z=bte+shrink*q
                elif name=='residual:wavelet_full':z=bte+resid['wavelet']
                else:z=bte+shrink*resid[name.split(':')[1]]
                emit(name,np.broadcast_to(z,(2,*z.shape)).copy());points[name]=z
            # Standardize cross-fitted latent residuals using only outer training groups.
            rs=StableScaler(clip=None).fit(res,sample_weight=w);target=rs.transform(res).astype('float32')
            cs=StableScaler().fit(np.concatenate((x[tr],btr),axis=1),sample_weight=w)
            ct=cs.transform(np.concatenate((x[tr],btr),axis=1)).astype('float32');ce=cs.transform(np.concatenate((x[te],bte),axis=1)).astype('float32')
            it,ie=features['wavelet'];trainpos={v:i for i,v in enumerate(tr)}
            for label in models:
                if label not in FIELD_MODELS:continue
                self.train_field(fold,label,cache,tr,te,trainpos,pos,ct,ce,it,ie,target,rs,bte,report,out)
        n,shards=report.finish();write_json(out/'audit.json',dict(scope='sampled anchor paired-assay development; no biological time or independent confirmation',provisional=cache.audit['provisional'],cache_sha256=digest(cache.path/'manifest.json'),prior_sha256=digest(prior) if prior else None,config=cfg,folds=fold_records,metrics=n,prediction_files=shards,dominant_exclusions=getattr(cache,'dominant_exclusions',[])))
        log(f'[complete] metrics={n} prediction_files={shards}')

    def train_field(self,fold,label,cache,tr,te,trainpos,pos,ct,ce,it,ie,target,rs,bte,report,out):
        cfg=self.cfg;device=self.device;seed_all(cfg['seed']+fold)
        control=label.startswith('control:');identity=label.endswith(':iid');flow=label.endswith(':flowmatch');gaussian=label.endswith(':gaussian');count=label.endswith(':count')
        a=np.concatenate((ct,np.zeros_like(it) if control else it),axis=1);b=np.concatenate((ce,np.zeros_like(ie) if control else ie),axis=1)
        net=(CountField if count else GaussianField if gaussian else FieldVelocity)(17,a.shape[1],cfg['hidden']).to(device);opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'])
        if count:
            shell=ShellSimplex.partition(torch.as_tensor(cache.data['counts'][tr])).reshape(len(tr),18).numpy();target=(shell/shell.sum(1,keepdims=True)).astype('float32')
        rho=0. if identity else cfg['rho'];train={};test={}
        def tensor(v):return torch.as_tensor(v,device=device,dtype=torch.float32).unsqueeze(0)
        for sid,(ix,g) in self.graphs.items():
            if ix[0] in trainpos:
                j=np.array([trainpos[v] for v in ix]);train[sid]=(tensor(target[j]),tensor(a[j]),g.torch(device,identity),str(cache.group[ix[0]]))
            else:
                j=np.array([pos[v] for v in ix]);test[sid]=(ix,j,tensor(b[j]),g.torch(device,identity))
        groups=sorted(set(v[-1] for v in train.values()));rng=np.random.default_rng(cfg['seed']+fold)
        log(f'[field] fold={fold} {label} condition={a.shape} graph={not identity} rho={rho} parameters={sum(p.numel() for p in net.parameters())}')
        for epoch in range(cfg['epochs']):
            losses=[];net.train()
            for group in rng.permutation(groups):
                pool=[sid for sid,v in train.items() if v[-1]==group];sid=rng.choice(pool);y,c,g,_=train[sid]
                opt.zero_grad(set_to_none=True);loss=net.loss(y,c,g,rho,flow=flow)
                if not torch.isfinite(loss):raise ValueError('Nonfinite field loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step();losses.append(float(loss.detach()))
            log(f'[train] fold={fold} model={label} epoch={epoch+1} slides={len(losses)} loss={np.mean(losses):.6f}')
        net.eval();torch.save(dict(model=net.state_dict(),label=label,config=cfg,condition_dim=a.shape[1],scope='training checkpoint only; not standalone inference'),out/'checkpoints'/f'{fold}_{label.replace(":","_")}.pt')
        for k,(sid,(ix,j,c,g)) in enumerate(test.items()):
            gen=torch.Generator(device=device).manual_seed(cfg['seed']+fold*100+k);start=time.perf_counter();samples=[]
            draws=2 if count else cfg['draws']
            for first in range(0,draws,cfg['draw_batch']):
                draw=min(cfg['draw_batch'],draws-first);samples.append(net.sample(c,g,rho,draw,gen,steps=16 if flow else 1).cpu().numpy())
            if device.type=='cuda':torch.cuda.synchronize()
            z=np.concatenate(samples)
            if count:mass=z
            else:
                z=rs.inverse_transform(z)+bte[j];mass=self.simplex.mass(torch.as_tensor(z,dtype=torch.float32)).numpy()
            draw=ProgramPanel.with_union(self.simplex.scores(torch.as_tensor(mass)).numpy());report.write(fold,label,ix,draw,time.perf_counter()-start,16 if flow else 1,mass)
