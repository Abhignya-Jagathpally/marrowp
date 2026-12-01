"""Specimen-grouped paired-assay study on frozen multiscale features."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

from marrow.common import log, seed_all, write_json
from marrow.biology.screen.main import sha
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.flow import MeanVelocity, ProgramSimplex
from marrow.multiscale.shells import ShellSimplex
from marrow.multiscale.contrastive import ScaleEncoder
from marrow.multiscale.validation import patient_metrics, pearson

NAMES=('wnt_camdr',*ProgramPanel.names)
SCALES=ProgramPanel.scales

class Cache:
    def __init__(self,path):
        self.path=Path(path); self.audit=json.loads((self.path/'manifest.json').read_text())
        if self.audit['registry_sha256']!=sha(Path(__file__).parents[1]/'biology/screen/registry.json'):raise ValueError('Cache registry mismatch')
        chunks={}; group=[]; stage=[]; slide=[]
        for row in self.audit['slides']:
            file=self.path/row['file']
            if sha(file)!=row['sha256']: raise ValueError(f'Cache hash mismatch: {file}')
            with np.load(file,allow_pickle=False) as z:
                for k in ('ids','xy','counts','texture','embedding','geometry','composition'):
                    chunks.setdefault(k,[]).append(z[k])
                n=len(z['ids'])
                if n!=row['centers'] or len(set(z['ids']))!=n: raise ValueError('Cache center IDs mismatch')
            group.extend([row['group']]*n);stage.extend([row['stage']]*n);slide.extend([row['slide']]*n)
        self.data={k:np.concatenate(v) for k,v in chunks.items()}
        self.group=np.asarray(group);self.stage=np.asarray(stage);self.slide=np.asarray(slide)
        counts=self.data['counts']; self.depth=counts.sum(-1)
        if counts.shape!=(len(group),3,6) or (counts<0).any() or (self.depth<=0).any() or not np.equal(counts,np.floor(counts)).all(): raise ValueError('Invalid integer targets')
        self.y=np.log1p(1e4*counts[...,:5]/self.depth[...,None]).astype('float32')
        for k,v in self.data.items():
            if k!='ids' and not np.isfinite(v).all(): raise ValueError(f'Nonfinite {k}')
        log(f'[load] centers={len(group)} specimens={len(set(slide))} groups={len(set(group))} count_shape={counts.shape} provisional={self.audit["provisional"]}')

    def views(self):
        d=self.data; g=d['geometry']; c=np.concatenate((g,d['composition']),-1); t=d['texture']; i=np.concatenate((t,d['embedding']),-1)
        center=np.repeat(i[:,:1,:],3,axis=1)
        local=np.concatenate((i[:,:2,:],i[:,1:2,:]),axis=1)
        return dict(geometry=g,control=c,texture=t,center=center,local=local,image=i,combined=np.concatenate((c,i),-1))

class Alignment(nn.Module):
    def __init__(self,dim,hidden):
        super().__init__();self.image=ScaleEncoder(dim,hidden,3);self.rna=ScaleEncoder(5,hidden,3)
    def forward(self,x,y,group,stage,slide,xy):
        # Same-stage cross-group negatives; nonoverlapping within-slide negatives.
        distant=torch.cdist(xy,xy)>128
        valid=((group[:,None]!=group[None,:])&(stage[:,None]==stage[None,:]))|((slide[:,None]==slide[None,:])&distant)
        eye=torch.eye(len(x),dtype=torch.bool,device=x.device); permitted=valid|eye
        rows=valid.any(1)
        if not rows.any(): return x.sum()*0
        a=F.normalize(self.image(x),dim=-1).transpose(0,1);b=F.normalize(self.rna(y),dim=-1).transpose(0,1)
        logits=(a@b.transpose(-1,-2))/.1; logits=logits.masked_fill(~permitted,-torch.inf)
        target=torch.arange(len(x),device=x.device)[rows].repeat(3)
        return (F.cross_entropy(logits[:,rows,:].flatten(0,1),target)+F.cross_entropy(logits.transpose(-1,-2)[:,rows,:].flatten(0,1),target))/2

class ProgramModel(nn.Module):
    def __init__(self,dim,hidden,kind,aligned=False):
        super().__init__();self.kind=kind;self.aligned=aligned
        self.alignment=Alignment(dim,hidden)
        self.shell=kind.startswith('shell_');self.d=17 if self.shell else 15
        self.base_kind=kind.removeprefix('shell_');self.head=MeanVelocity(self.d,3*hidden,2*hidden) if self.base_kind in ('meanflow','flowmatch') else nn.Sequential(nn.Linear(3*hidden,2*hidden),nn.SiLU(),nn.Linear(2*hidden,18 if self.base_kind=='count' else 2*self.d if self.base_kind=='gaussian' else self.d))
    def context(self,x): return self.alignment.image(x).flatten(1)
    def loss(self,x,y,counts,residual,group,stage,slide,xy,weight):
        c=self.context(x); target=y.flatten(1)
        if self.base_kind=='count':
            # Equal center/scale contribution; counts enter only supervision, not the condition.
            if self.shell:
                shell=ShellSimplex.partition(counts).flatten(1);fraction=shell/shell.sum(-1,keepdim=True)
                loss=-(fraction*self.head(c).log_softmax(-1)).sum(-1).mean()
            else:
                fraction=counts/counts.sum(-1,keepdim=True)
                pred=self.head(c).reshape(-1,3,6).log_softmax(-1)
                loss=-(fraction*pred).sum(-1).mean()
        elif self.base_kind in ('flowmatch','meanflow'):
            t=torch.rand_like(target[:,:1]);loss=self.head.loss(target,c,times=(t,t) if self.base_kind=='flowmatch' else None)
        elif self.base_kind=='gaussian':
            loc,ls=self.head(c).chunk(2,-1);ls=ls.clamp(-4,3);loss=(ls+.5*((target-loc)*(-ls).exp()).square()).mean()
        else: loss=(self.head(c)-target).square().mean()
        align=self.alignment(x,residual,group,stage,slide,xy) if self.aligned else loss.new_zeros(())
        return loss+weight*align,loss.detach(),align.detach()
    @torch.no_grad()
    def sample(self,x,draws,g):
        c=self.context(x)
        if self.base_kind=='count':
            if self.shell:
                s=self.head(c).softmax(-1).reshape(-1,3,6);return s.unsqueeze(0).expand(draws,-1,-1,-1),'mass'
            s=torch.log1p(1e4*self.head(c).reshape(-1,3,6).softmax(-1)[...,:5]);return s.unsqueeze(0).expand(draws,-1,-1,-1),True
        if self.base_kind=='meanflow': return self.head.sample(c,draws,g),False
        if self.base_kind=='flowmatch':
            condition=c.repeat(draws,1); z=torch.randn((len(condition),self.d),device=c.device,generator=g)
            for step in range(16,0,-1):
                t=torch.full_like(z[:,:1],step/16);z=z-self.head(z,t,t,condition)/16
            return z.reshape(draws,len(c),self.d),False
        if self.base_kind=='gaussian':
            loc,ls=self.head(c).chunk(2,-1);z=torch.randn((draws,*loc.shape),device=c.device,generator=g);return loc+ls.clamp(-4,3).exp()*z,False
        return self.head(c).unsqueeze(0).expand(draws,-1,-1),False

class BalancedBatches:
    def __init__(self,groups,rows,per_group,seed):
        self.pool=[rows[groups[rows]==g] for g in np.unique(groups[rows])];self.n=per_group;self.rng=np.random.default_rng(seed)
    def __iter__(self):
        # Fixed equal contribution per group; no duplicate anchors in a batch.
        while True:
            size=min(self.n,min(map(len,self.pool)))
            yield np.concatenate([self.rng.choice(p,size,replace=False) for p in self.pool])

class PredictionWriter:
    def __init__(self,out,chunk): self.out=Path(out);self.out.mkdir();self.chunk=chunk;self.index=[]
    def write(self,fold,label,slide,ids,xy,actual,draws,counts,mass=None):
        for j in range(0,len(ids),self.chunk):
            sl=slice(j,j+self.chunk);name=f'{fold}_{label.replace(chr(58),chr(95))}_{slide}_{j:06d}.npz';p=self.out/name
            payload=dict(ids=ids[sl],xy=xy[sl],actual=actual[sl].astype('float32'),draws=draws[:,sl].astype('float32'),counts=counts[sl]);
            if mass is not None:payload['shell_mass']=mass[:,sl].astype('float32')
            np.savez_compressed(p,**payload)
            self.index.append(dict(fold=fold,model=label,slide=slide,file=name,rows=len(ids[sl]),bytes=p.stat().st_size,sha256=sha(p)))
    def finish(self): write_json(self.out/'index.json',self.index)

class HumanStudy:
    def __init__(self,cfg,device): self.cfg=cfg;self.device=torch.device(device);self.simplex=ProgramSimplex()
    def run(self,cache,out):
        cfg=self.cfg;seed_all(cfg['seed']);torch.set_num_threads(cfg['threads']);out=Path(out);out.mkdir(parents=True,exist_ok=False)
        writer=PredictionWriter(out/'predictions',cfg['export_chunk']); ck=out/'checkpoints';ck.mkdir();rows=[];folds=[];displacements=[];burdens=[];raw_medians=[]
        data=cache.data; p=cache.group; stage=cache.stage; slide=cache.slide; views=cache.views(); counts=data['counts']
        latent=self.simplex.encode(torch.from_numpy(cache.y)).numpy(); shell_latent=ShellSimplex().encode(torch.from_numpy(counts)).numpy(); actual=ProgramPanel.with_union(cache.y)
        groupid=np.unique(p,return_inverse=True)[1];stageid=np.unique(stage,return_inverse=True)[1];slideid=np.unique(slide,return_inverse=True)[1]
        variants=cfg['variants']; log(f'[study] variants={variants} folds={cfg["folds"]} draws={cfg["draws"]} device={self.device}')
        for fold,(tr,te) in enumerate(GroupKFold(cfg['folds']).split(np.zeros(len(p)),groups=p)):
            if set(p[tr])&set(p[te]): raise ValueError('Group leakage')
            log(f'[fold] {fold} train={sorted(set(p[tr]))} test={sorted(set(p[te]))} rows={len(tr)}/{len(te)}')
            folds.append(dict(fold=fold,train=sorted(set(p[tr])),test=sorted(set(p[te])),test_slides=sorted(set(slide[te]))))
            weights=np.array([1/np.sum(p[tr]==g) for g in p[tr]]); weights*=len(weights)/weights.sum()
            mu=np.average(latent[tr],axis=0,weights=weights); sd=np.sqrt(np.average((latent[tr]-mu)**2,axis=0,weights=weights)).clip(.01)
            y=((latent-mu)/sd).astype('float32');smu=np.average(shell_latent[tr],axis=0,weights=weights);ssd=np.sqrt(np.average((shell_latent[tr]-smu)**2,axis=0,weights=weights)).clip(.01); sy=((shell_latent-smu)/ssd).astype('float32');scalers={};design={}
            for k,v in views.items():
                flat=v.reshape(len(v),-1);sc=StandardScaler().fit(flat[tr],sample_weight=weights);scalers[k]=sc;design[k]=sc.transform(flat).reshape(v.shape).astype('float32')
            control=design['control'].reshape(len(p),-1)
            nuisance=Ridge(alpha=cfg['ridge_alpha']).fit(control[tr],y[tr].reshape(len(tr),-1),sample_weight=weights)
            residual=(y.reshape(len(p),-1)-nuisance.predict(control)).reshape(y.shape).astype('float32')
            def decode(samples):return self.simplex.decode(torch.from_numpy(samples.reshape(-1,len(te),3,5))*torch.from_numpy(sd)+torch.from_numpy(mu)).numpy()
            def evaluate(label,draws,seconds,nfe,mass=None):
                draws=draws.astype('float32')
                if not np.isfinite(draws).all():raise ValueError(f'Nonfinite predictions {label}')
                union=ProgramPanel.with_union(draws)
                for sid in np.unique(slide[te]):
                    m=slide[te]==sid; ii=te[m]; result=patient_metrics(actual[ii],union[:,m],slide[ii],NAMES,SCALES)
                    
                    for r in result:
                        r['slide']=r.pop('patient');s=SCALES.index(r['radius_um']);k=NAMES.index(r['program']);obs=actual[ii,s,k];pred=np.median(union[:,m,s,k],axis=0);r['centered_mae']=float(np.mean(np.abs((obs-np.median(obs))-(pred-np.median(pred)))));r['centered_baseline_mae']=float(np.mean(np.abs(obs-np.median(obs))));r['median_bias']=float(np.median(pred)-np.median(obs));rows.append(dict(fold=fold,model=label,group=p[ii[0]],stage=stage[ii[0]],sampling_seconds=seconds,nfe_per_draw=nfe,**r))
                    # Sampled-anchor burden; not a whole-biopsy absolute quantity.
                    pred=np.median(union[:,m],axis=0)
                    for s,rad in enumerate(SCALES):
                        for k,name in enumerate(NAMES):burdens.append(dict(fold=fold,model=label,slide=sid,stage=stage[ii[0]],radius_um=rad,program=name,observed_mean=float(actual[ii,s,k].mean()),predicted_mean=float(pred[:,s,k].mean())))
                    # Descriptive physical displacement controls for the original primary endpoint.
                    xy=data['xy'][ii];tree=cKDTree(xy);a=actual[ii,1,0];b=pred[:,1,0]
                    for dx,dy in [(256,0),(-256,0),(0,256),(0,-256),(512,0),(-512,0),(0,512),(0,-512)]:
                        dist,j=tree.query(xy+np.array([dx,dy]));keep=(dist<=64)&(j!=np.arange(len(j)))
                        q=pearson(a[keep],b[keep]) if keep.sum()>=30 else np.nan;v=pearson(a[keep],b[j[keep]]) if keep.sum()>=30 else np.nan
                        displacements.append(dict(fold=fold,model=label,slide=sid,stage=stage[ii[0]],dx_um=dx,dy_um=dy,pairs=int(keep.sum()),aligned_pearson=q,displaced_pearson=v,gain=q-v))
                    writer.write(fold,label,sid,data['ids'][ii],data['xy'][ii],actual[ii],draws[:,m],counts[ii],None if mass is None else mass[:,m])
                log(f'[evaluate] fold={fold} {label} draws={draws.shape} nfe={nfe} seconds={seconds:.3f}')
            # Target-wise weighted median gives the MAE-optimal training-only constant
            # independently for each endpoint. It is not a coherent joint generator.
            f=actual[tr].reshape(len(tr),-1); o=np.argsort(f,axis=0); cs=np.cumsum(weights[o],axis=0)
            median=np.take_along_axis(f,o,axis=0)[(cs>=weights.sum()/2).argmax(0),np.arange(f.shape[1])].reshape(3,6)
            for sid in np.unique(slide[te]):
                ii=te[slide[te]==sid]
                for s,rad in enumerate(SCALES):
                    for k,name in enumerate(NAMES):
                        raw_medians.append(dict(fold=fold,slide=sid,radius_um=rad,program=name,median=float(median[s,k]),mae=float(np.mean(abs(actual[ii,s,k]-median[s,k])))))
            for label in variants:
                seed_all(cfg['seed']+fold);start=time.perf_counter()
                if label=='marginal':
                    # Unconditional training-cohort distribution with equal group probability.
                    rng=np.random.default_rng(cfg['seed']+fold)
                    choose=rng.choice(tr,size=cfg['draws'],replace=True,p=weights/weights.sum())
                    raw=np.repeat(y[choose,None,:,:],len(te),axis=1).reshape(cfg['draws'],len(te),15)
                    evaluate(label,decode(raw),time.perf_counter()-start,0)
                    continue
                if label=='constant':
                    # Exact patient-balanced weighted median per latent coordinate.
                    flat=y[tr].reshape(len(tr),-1); order=np.argsort(flat,axis=0); cum=np.cumsum(weights[order],axis=0); v=np.take_along_axis(flat,order,axis=0)[(cum>=weights.sum()/2).argmax(0),np.arange(flat.shape[1])]
                    raw=np.broadcast_to(v,(cfg['draws'],len(te),15)).copy().astype('float32');evaluate(label,decode(raw),time.perf_counter()-start,0);continue
                view,kind,*opt=label.split(':');x=design[view];aligned='clip' in opt
                if kind=='ridge':
                    reg=Ridge(alpha=cfg['ridge_alpha']).fit(x[tr].reshape(len(tr),-1),y[tr].reshape(len(tr),-1),sample_weight=weights)
                    v=reg.predict(x[te].reshape(len(te),-1));raw=np.broadcast_to(v,(cfg['draws'],*v.shape)).copy().astype('float32')
                    np.savez(ck/f'{fold}_{view}_ridge.npz',coef=reg.coef_,intercept=reg.intercept_,x_mean=scalers[view].mean_,x_scale=scalers[view].scale_,y_mean=mu,y_scale=sd)
                    evaluate(label,decode(raw),time.perf_counter()-start,0);continue
                is_shell=kind.startswith('shell_'); target=sy if is_shell else y; ym,ys=(smu,ssd) if is_shell else (mu,sd)
                model=ProgramModel(x.shape[-1],cfg['hidden'],kind,aligned).to(self.device);optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr']);batches=iter(BalancedBatches(p,tr,cfg['per_group'],cfg['seed']+fold))
                def tensor(a,idx,dtype=None):return torch.as_tensor(a[idx],dtype=dtype,device=self.device)
                model.train()
                for epoch in range(cfg['epochs']):
                    losses=[];als=[]
                    for _ in range(cfg['steps_per_epoch']):
                        ii=next(batches);optim.zero_grad(set_to_none=True)
                        loss,pred,al=model.loss(tensor(x,ii),tensor(target,ii),tensor(counts,ii,torch.float32),tensor(residual,ii),tensor(groupid,ii),tensor(stageid,ii),tensor(slideid,ii),tensor(data['xy'],ii,torch.float32),cfg['align_weight'])
                        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step();losses.append(pred.item());als.append(al.item())
                    log(f'[train] fold={fold} {label} epoch={epoch+1} batch_rows={len(ii)} pred={np.mean(losses):.5f} align={np.mean(als):.5f}')
                model.eval(); g=torch.Generator(device=self.device).manual_seed(cfg['seed']+fold+1000);chunks=[];start=time.perf_counter()
                for ii in np.array_split(te,max(1,int(np.ceil(len(te)/cfg['eval_batch'])))):
                    sample,is_score=model.sample(tensor(x,ii),cfg['draws'],g);chunks.append(sample.cpu().numpy())
                raw=np.concatenate(chunks,axis=1);mass=None
                if is_score=='mass':mass=raw.astype('float32');draws=ShellSimplex.scores(torch.from_numpy(mass)).numpy()
                elif is_score:draws=raw
                elif is_shell:
                    mass=ShellSimplex().mass(torch.from_numpy(raw)*torch.from_numpy(ssd)+torch.from_numpy(smu)).numpy().astype('float32');draws=ShellSimplex.scores(torch.from_numpy(mass)).numpy()
                else:draws=decode(raw)
                torch.save(dict(model=model.state_dict(),view=view,kind=kind,aligned=aligned,hidden=cfg['hidden'],input_dim=x.shape[-1],x_mean=torch.from_numpy(scalers[view].mean_),x_scale=torch.from_numpy(scalers[view].scale_),y_mean=torch.from_numpy(ym),y_scale=torch.from_numpy(ys)),ck/f'{fold}_{label.replace(":","_")}.pt')
                evaluate(label,draws,time.perf_counter()-start,16 if kind.endswith('flowmatch') else 1,mass)
        table=pd.DataFrame(rows);table.to_csv(out/'specimen_metrics.csv',index=False);writer.finish();pd.DataFrame(displacements).to_csv(out/'spatial_controls.csv',index=False);pd.DataFrame(burdens).to_csv(out/'stage_burden.csv',index=False);pd.DataFrame(raw_medians).to_csv(out/'target_median_baseline.csv',index=False)
        # One primary endpoint, paired comparison on common groups; no inferential p-value from development CV.
        primary=table.query('radius_um==30 and program=="wnt_camdr"')
        primary.to_csv(out/'primary.csv',index=False)
        group=primary.groupby(['model','group'],as_index=False).agg(stage=('stage',lambda x: x.iloc[0] if x.nunique()==1 else 'mixed'),pearson=('pearson','mean'),mae=('mae','mean'),crps=('crps','mean'))
        base=group[group.model=='control:ridge'].set_index('group'); gains=[]
        for _,r in group.iterrows():
            if r.group in base.index:
                b=base.loc[r.group];gains.append(dict(model=r.model,group=r.group,stage=r.stage,pearson_gain=r.pearson-b.pearson,mae_gain=b.mae-r.mae,crps_gain=b.crps-r.crps))
        pd.DataFrame(gains).to_csv(out/'primary_paired.csv',index=False)
        contrasts=[('combined:ridge','control:ridge'),('combined:point','control:point'),('combined:shell_meanflow','control:shell_meanflow'),('combined:shell_meanflow:clip','combined:shell_meanflow'),('image:shell_meanflow:clip','image:shell_meanflow'),('image:shell_meanflow','image:shell_flowmatch'),('image:shell_meanflow','image:gaussian'),('image:shell_meanflow','image:meanflow'),('image:point:clip','image:point'),('image:ridge','texture:ridge'),('local:point','center:point'),('image:point','local:point'),('image:shell_meanflow','local:shell_meanflow'),('local:shell_meanflow','center:shell_meanflow'),('image:shell_meanflow','marginal')]
        paired=[]
        for candidate,reference in contrasts:
            a=group[group.model==candidate].set_index('group'); b=group[group.model==reference].set_index('group')
            for g in a.index.intersection(b.index):
                paired.append(dict(candidate=candidate,reference=reference,group=g,stage=a.loc[g,'stage'],pearson_gain=a.loc[g,'pearson']-b.loc[g,'pearson'],mae_gain=b.loc[g,'mae']-a.loc[g,'mae'],crps_gain=b.loc[g,'crps']-a.loc[g,'crps']))
        pd.DataFrame(paired).to_csv(out/'matched_contrasts.csv',index=False)
        table.groupby(['model','radius_um','program'],as_index=False).agg(specimens=('slide','nunique'),valid_pearson=('pearson','count'),median_pearson=('pearson','median'),mean_mae=('mae','mean'),mean_crps=('crps','mean'),mean_coverage=('coverage90','mean')).to_csv(out/'summary.csv',index=False)
        write_json(out/'audit.json',dict(scope='development only; paired assay coordinates; no clinical inference',provisional=cache.audit['provisional'],cache_sha256=sha(cache.path/'manifest.json'),config=cfg,folds=folds,rows=len(rows),prediction_shards=len(writer.index)))
        log(f'[complete] metrics={len(rows)} prediction_shards={len(writer.index)}')
