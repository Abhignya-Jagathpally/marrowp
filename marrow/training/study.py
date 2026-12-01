from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline

from marrow.common import log, write_json, seed_all
from marrow.models.encoder import MorphologyEncoder
from marrow.models.baselines import EndpointBaseline
from marrow.training.trainer import Trainer
from marrow.evaluation.metrics import measured, evaluate, records, patient_metrics, recoverability, reliability, weighted_medians


class CompositionDiagnostic:
    def fit_predict(self, fit, test, emb, registry):
        if any(t.cell_types is None for t in fit+test):
            log('[composition] skipped: measured annotations missing'); return []
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(np.concatenate([t.cell_types for t in fit])[:,None])
        def features(t, variant):
            c=enc.transform(t.cell_types[:,None]); n,_=t.graph.pool(c,np.ones(len(c),bool))
            x=[t.geometry,c,n]
            if variant!='composition': x.append(emb[t.slide])
            if variant=='composition_joint': x.append(t.graph.pool(emb[t.slide],np.ones(len(c),bool))[0])
            return np.column_stack(x)
        result=[]
        for variant in ('composition','composition_local','composition_joint'):
            x=np.concatenate([features(t,variant) for t in fit]); y=np.concatenate([measured(t,registry)[0] for t in fit]); groups=np.concatenate([[t.patient]*len(t.ids) for t in fit])
            predictions={t.slide:np.full((len(t.ids),y.shape[1]),np.nan) for t in test}
            for k in range(y.shape[1]):
                ok=np.isfinite(y[:,k]); p,n=np.unique(groups[ok],return_counts=True); counts=dict(zip(p,n))
                if not ok.any(): continue
                weights=np.array([1/counts[g] for g in groups[ok]]); weights*=len(weights)/weights.sum()
                model=make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(x[ok],y[ok,k],standardscaler__sample_weight=weights,ridge__sample_weight=weights)
                for t in test: predictions[t.slide][:,k]=model.predict(features(t,variant))
            for t in test:
                actual,names=measured(t,registry); result.append(records(t,names,actual,predictions[t.slide],variant,-1))
            log(f'[composition] {variant}: design={x.shape}, targets={y.shape[1]}, diagnostic only')
        return result


class PatientStudy:
    def __init__(self,cfg,registry,device,out):
        self.cfg,self.registry,self.device,self.out=cfg,registry,device,Path(out)
        self.out.mkdir(parents=True,exist_ok=True)

    def run(self,tissues):
        patients=np.array(sorted({t.patient for t in tissues}),dtype=object); cfg=self.cfg
        if len(patients)<cfg['evaluation']['folds'] or cfg['evaluation']['folds']<2:
            raise ValueError('Insufficient patients for requested folds')
        folds=[]; frames=[]
        for fold,(tr,te) in enumerate(KFold(cfg['evaluation']['folds'],shuffle=True,random_state=cfg['seed']).split(patients)):
            train,test=set(patients[tr]),set(patients[te]); assert not train & test
            fit=[t for t in tissues if t.patient in train]; held=[t for t in tissues if t.patient in test]
            folds.append(dict(fold=fold,fit=sorted(train),test=sorted(test)))
            log(f'[fold] {fold}: fit patients={len(train)}, test patients={len(test)}, fit cells={sum(len(t.ids) for t in fit)}, heldout cells={sum(len(t.ids) for t in held)}')
            enc=MorphologyEncoder(cfg,self.device,cfg['seed']+fold).fit(fit); emb=enc.transform(tissues)
            trainer=Trainer(cfg,self.registry,self.device,cfg['seed']+fold)
            median=weighted_medians(fit,self.registry)
            for t in held:
                y,names=measured(t,self.registry); frames.append(records(t,names,y,np.broadcast_to(median,y.shape),'median',fold))
            for variant in cfg['evaluation']['variants']:
                model=trainer.fit(fit,emb,variant)
                for t in held:
                    frames.append(evaluate(t,self.registry,trainer.predict(model,t,emb[t.slide],variant),variant,fold))
            for baseline in cfg['evaluation'].get('endpoint_baselines', []):
                frames.extend(EndpointBaseline(baseline, cfg['seed']+fold).run(fit, held, emb, self.registry, fold))
            if cfg['evaluation'].get('composition',False):
                for frame in CompositionDiagnostic().fit_predict(fit,held,emb,self.registry):
                    frame['fold']=fold; frames.append(frame)
        frame=pd.concat(frames,ignore_index=True)
        keys=['slide','cell_id','endpoint','variant']
        if frame.duplicated(keys).any(): raise ValueError('Duplicate OOF records')
        write_json(self.out/'folds.json',folds)
        self.report(frame,'oof')
        pd.concat([reliability(t,self.registry,cfg['seed']+i) for i,t in enumerate(tissues)]).to_csv(self.out/'reliability.csv',index=False)
        self.final_fit(tissues)

    def report(self,frame,prefix):
        frame.to_csv(self.out/f'{prefix}_predictions.csv.gz',index=False,compression='gzip')
        metrics=patient_metrics(frame); metrics.to_csv(self.out/f'{prefix}_patient_metrics.csv',index=False)
        if not metrics.empty:
            summary=metrics.groupby(['endpoint','variant']).agg(patients=('patient','nunique'),mean_mae=('mae','mean'),median_spearman=('spearman','median')).reset_index()
            summary.to_csv(self.out/f'{prefix}_summary.csv',index=False)
            recoverability(metrics,self.cfg).to_csv(self.out/f'{prefix}_recoverability.csv',index=False)
            primary=summary[summary.endpoint==self.cfg['evaluation']['primary']]
            log(f'[report] {prefix}: prediction rows={len(frame)}, patient metrics={len(metrics)}\n{primary.to_string(index=False)}')
            if 'cell_type' in frame:
                strat=[]
                for label, part in frame.groupby('cell_type'):
                    m=patient_metrics(part); m['cell_type']=label; strat.append(m)
                pd.concat(strat,ignore_index=True).to_csv(self.out/f'{prefix}_cell_type_metrics.csv',index=False)

    def final_fit(self,tissues):
        cfg=self.cfg; patients=sorted({t.patient for t in tissues}); rng=np.random.default_rng(cfg['seed'])
        n=cfg['evaluation']['calibration_patients']
        if n<0 or n>=len(patients)-1: raise ValueError('Invalid final calibration allocation')
        cal=set(map(str,rng.permutation(patients)[:n])); fit=[t for t in tissues if t.patient not in cal]; calibration=[t for t in tissues if t.patient in cal]
        variant=cfg['evaluation']['deployment_variant']
        enc=MorphologyEncoder(cfg,self.device,cfg['seed']).fit(fit); emb=enc.transform(tissues)
        trainer=Trainer(cfg,self.registry,self.device,cfg['seed']); model=trainer.fit(fit,emb,variant)
        widths={}; alpha=cfg['evaluation']['alpha']; fraction=cfg['evaluation']['within_patient_fraction']
        if not 0<alpha<1 or not 0<fraction<=1: raise ValueError('Invalid calibration settings')
        if calibration:
            f=pd.concat([evaluate(t,self.registry,trainer.predict(model,t,emb[t.slide],variant),variant,-1) for t in calibration]); f['error']=(f.actual-f.predicted).abs()
            for endpoint,g in f.groupby('endpoint'):
                scores=g.groupby('patient').error.quantile(fraction,interpolation='higher').dropna().sort_values().to_numpy(); rank=int(np.ceil((len(scores)+1)*(1-alpha)))
                widths[endpoint]=float(scores[rank-1]) if rank<=len(scores) else None
        log(f'[checkpoint] prespecified={variant}, fit={len(patients)-len(cal)}, calibration={len(cal)}, finite_intervals={sum(v is not None for v in widths.values())}/{len(widths)}; null means abstain from finite interval')
        torch.save(dict(config=cfg,registry=self.registry.spec,encoder=enc.state(),model=model.state_dict(),embedding_dim=next(iter(emb.values())).shape[1],variant=variant,development_patients=patients,development_slides=[t.slide for t in tissues],fit_patients=sorted(set(patients)-cal),calibration_patients=sorted(cal),widths=widths),self.out/'model.pt')
        write_json(self.out/'calibration.json',dict(alpha=alpha,within_patient_fraction=fraction,patients=sorted(cal),half_widths=widths))
