import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge

from marrow.common import config, seed_all
from marrow.multiscale.contrastive import PairedAlignment
from marrow.multiscale.flow import MeanVelocity, ProgramSimplex
from marrow.multiscale.programs import ProgramPanel
from marrow.multiscale.validation import PatientFolds, patient_metrics


class ConditionalModel(nn.Module):
    def __init__(self, image_dim, scales, programs, hidden, kind, aligned):
        super().__init__()
        self.kind, self.aligned = kind, aligned
        self.alignment = PairedAlignment(image_dim, programs, hidden, scales)
        d = scales*programs
        if kind in ('meanflow','flowmatch'):
            self.head = MeanVelocity(d, scales*hidden, hidden*2)
        elif kind in ('point','gaussian'):
            self.head = nn.Sequential(nn.Linear(scales*hidden,hidden*2),nn.SiLU(),nn.Linear(hidden*2,d*(2 if kind=='gaussian' else 1)))
        else:
            raise ValueError(kind)

    def loss(self, x, y, group, weight):
        c=self.alignment.context(x); target=y.flatten(1)
        if self.kind in ('meanflow','flowmatch'):
            t=torch.rand_like(target[:,:1])
            loss=self.head.loss(target,c,times=(t,t)) if self.kind=='flowmatch' else self.head.loss(target,c)
        elif self.kind=='gaussian':
            loc, logscale=self.head(c).chunk(2,dim=-1); logscale=logscale.clamp(-4,3)
            loss=(logscale+0.5*((target-loc)*torch.exp(-logscale)).square()).mean()
        else:
            loss=(self.head(c)-target).square().mean()
        align=self.alignment(x,y,group) if self.aligned else loss.new_zeros(())
        return loss+weight*align, loss.detach(), align.detach()

    @torch.no_grad()
    def sample(self,x,draws,generator):
        c=self.alignment.context(x)
        if self.kind=='meanflow':
            return self.head.sample(c,draws,generator)
        if self.kind=='flowmatch':
            condition=c.repeat(draws,1)
            z=torch.randn((len(condition),self.head.output_dim),generator=generator,device=c.device,dtype=c.dtype)
            for step in range(16,0,-1):
                t=torch.full_like(z[:,:1],step/16)
                z=z-self.head(z,t,t,condition)/16
            return z.reshape(draws,len(c),-1)
        if self.kind=='gaussian':
            loc,logscale=self.head(c).chunk(2,dim=-1)
            z=torch.randn((draws,*loc.shape),generator=generator,device=loc.device,dtype=loc.dtype)
            return loc+logscale.clamp(-4,3).exp()*z
        return self.head(c).unsqueeze(0).expand(draws,-1,-1)


class SmokeCohort:
    """Planted signal only; not a biological or clinical benchmark."""
    @staticmethod
    def create(seed, patients, cells):
        rng=np.random.default_rng(seed)
        features, scores, controls, groups=[],[],[],[]
        for p in range(patients):
            xy=rng.uniform(0,200,(cells,2)); identity=rng.integers(0,3,cells)
            c=np.eye(3)[identity]; state=np.sin(xy[:,0]/35)+rng.normal(0,.3,cells)
            a=np.column_stack((state+.3*c[:,0],state*.5+c[:,0],-state*.4+c[:,0],c[:,1]+state*.2,c[:,2]-state*.2))
            a+=rng.normal(0,.3,a.shape)-3
            prob=np.exp(a)/(1+np.exp(a).sum(1,keepdims=True))
            counts=np.array([rng.multinomial(200,np.append(q,1-q.sum())) for q in prob])
            x=np.column_stack((state,c,rng.normal(0,.3,(cells,4))))
            s=[]; f=[]; g=[]
            for radius in ProgramPanel.scales:
                adj=np.eye(cells,dtype=bool) if radius==0 else np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)<=radius
                pooled=adj@counts
                s.append(np.log1p(10000*pooled[:,:5]/pooled.sum(1,keepdims=True)))
                f.append((adj@x)/adj.sum(1,keepdims=True));g.append((adj@c)/adj.sum(1,keepdims=True))
            features.append(np.stack(f,1));scores.append(np.stack(s,1));controls.append(np.concatenate([np.stack(g,1).reshape(cells,-1),xy/200],1));groups.extend([p]*cells)
        x,y,c,p=map(np.concatenate,(features,scores,controls,[np.asarray(groups)]))
        print(f'[fixture] synthetic patients={len(np.unique(p))} rows={len(p)} image_features={x.shape} molecular_targets={y.shape} control_features={c.shape}',flush=True)
        return x.astype('float32'),y.astype('float32'),c.astype('float32'),p


class ResearchSmoke:
    def __init__(self,cfg):
        self.cfg=cfg
        self.transform=ProgramSimplex()

    def run(self,out):
        cfg=self.cfg; seed_all(cfg['seed']); torch.set_num_threads(cfg['threads'])
        x,y,control,p=SmokeCohort.create(cfg['seed'],cfg['patients'],cfg['cells_per_patient'])
        x,y=torch.from_numpy(x),torch.from_numpy(y)
        latent=self.transform.encode(y)
        names=('wnt_camdr',*ProgramPanel.names); rows=[]; receipt=[]
        for fold,(tr,te) in enumerate(PatientFolds(p,cfg['folds'])):
            print(f'[fold] {fold} train_patients={np.unique(p[tr]).tolist()} test_patients={np.unique(p[te]).tolist()} train_rows={len(tr)} test_rows={len(te)}',flush=True)
            mu=latent[tr].mean(0); sd=latent[tr].std(0,unbiased=False).clamp_min(.01)
            train_y=(latent[tr]-mu)/sd
            xt=x[tr]; xv=x[te]; groups=torch.tensor(p[tr]); expected=ProgramPanel.with_union(y[te].numpy())
            def evaluate(name,samples):
                draws=self.transform.decode(samples.reshape(-1,len(te),len(ProgramPanel.scales),len(ProgramPanel.names))*sd+mu).numpy()
                rec=patient_metrics(expected,ProgramPanel.with_union(draws),p[te],names,ProgramPanel.scales)
                rows.extend(dict(fold=fold,model=name,**r) for r in rec)
                print(f'[evaluate] {name}: predictions={draws.shape} specimen_metrics={len(rec)}',flush=True)
            evaluate('constant',train_y.flatten(1).median(0).values.view(1,1,-1).expand(cfg['draws'],len(te),-1))
            for name,design in [('control_ridge',control),('image_ridge',x.flatten(1).numpy()),('control_image_ridge',np.concatenate([control,x.flatten(1).numpy()],axis=1))]:
                point=Ridge(alpha=1).fit(design[tr],train_y.flatten(1).numpy()).predict(design[te])
                evaluate(name,torch.tensor(point,dtype=x.dtype).unsqueeze(0).repeat(cfg['draws'],1,1))
            for kind in ('point','gaussian','flowmatch','meanflow'):
                for aligned in (False,True):
                    seed_all(cfg['seed']+fold)
                    model=ConditionalModel(x.shape[-1],len(ProgramPanel.scales),len(ProgramPanel.names),cfg['hidden'],kind,aligned)
                    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
                    label=kind+('_clip' if aligned else '_plain')
                    # Full-batch fixture; production training must use patient-balanced spatial batches.
                    for epoch in range(cfg['epochs']):
                        optimizer.zero_grad(set_to_none=True)
                        loss,pred,align=model.loss(xt,train_y,groups,cfg['align_weight'])
                        loss.backward();optimizer.step()
                        if epoch==0 or epoch==cfg['epochs']-1:
                            print(f'[train] fold={fold} {label} epoch={epoch+1} loss={loss.item():.5f} predictive={pred.item():.5f} contrastive={align.item():.5f}',flush=True)
                    model.eval(); g=torch.Generator().manual_seed(cfg['seed']+fold+1000)
                    evaluate(label,model.sample(xv,cfg['draws'],g))
            receipt.append(dict(fold=fold,train=np.unique(p[tr]).tolist(),test=np.unique(p[te]).tolist()))
        out=Path(out);out.mkdir(parents=True,exist_ok=False)
        with (out/'patient_metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        (out/'audit.json').write_text(json.dumps(dict(scope='synthetic software smoke; not biological evidence',config=cfg,folds=receipt,rows=len(rows),torch=str(torch.__version__)),indent=2)+'\n')
        print(f'[complete] patient_metrics={len(rows)} out={out}',flush=True)


def run(config_path,out):
    ResearchSmoke(config(config_path)).run(out)
