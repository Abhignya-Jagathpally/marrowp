"""Regional study: locked all-view external comparison and resolution-specific evidence."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.stats import binomtest, spearmanr
from marrow.common import log, write_json, digest
from marrow.data.regions import RegionBuilder, region_targets, region_reliability
from marrow.models.region_predictor import RegionPredictor, views, information_view


class RegionalStudy:
    def __init__(self,cfg,registry,out):
        self.cfg,self.registry,self.out=cfg,registry,Path(out)
        self.settings=cfg['regional']; self.out.mkdir(parents=True,exist_ok=True)

    def fit(self,regions,scale,variants):
        rows=[r for r in regions if r.scale==scale]; groups=np.concatenate([[r.patient]*len(r.grid) for r in rows]); y=np.concatenate([region_targets(r,self.registry) for r in rows]); result={}
        for variant in variants:
            x=np.concatenate([views(r,variant) for r in rows]); models=[]
            for k,name in enumerate(self.registry.names):
                log(f'[fit] {scale}um {name} {variant}: input={x.shape}, finite_labels={np.isfinite(y[:,k]).sum()}')
                nonnegative=self.registry.programs[name].get('transform','abundance')=='abundance'
                models.append(RegionPredictor(self.settings,self.cfg['seed']).fit(x,y[:,k],groups,variant,nonnegative))
            result[variant]=models
        return result

    def predict(self,regions,models,fold,measured=True):
        output=[]
        for r in regions:
            y=region_targets(r,self.registry) if measured else np.full((len(r.grid),len(self.registry.names)),np.nan)
            for variant,estimators in models[r.scale].items():
                view=information_view(variant)
                if not measured and (view.startswith('composition') or view=='shifted'): continue
                if view.startswith('composition') and r.composition is None: continue
                x=views(r,variant); pred=np.column_stack([m.predict(x) for m in estimators]);
                for k,name in enumerate(self.registry.names):
                    output.append(pd.DataFrame(dict(patient=r.patient,slide=r.slide,scale_um=r.scale,grid_x=r.grid[:,0],grid_y=r.grid[:,1],n_cells=r.n_cells,endpoint=name,variant=variant,fold=fold,actual=y[:,k],predicted=pred[:,k])))
                log(f'[predict] {r.slide} {r.scale}um {variant}: {x.shape} -> {pred.shape}, range={pred.min():.5g}..{pred.max():.5g}')
        if not output: raise ValueError('No prediction records')
        return pd.concat(output,ignore_index=True)

    def reliability(self,regions,prefix):
        rows=[]
        for i,r in enumerate(regions): rows.extend(region_reliability(r,self.registry,self.cfg['seed']+i,self.settings['thinning_repeats']))
        data=pd.DataFrame(rows); data.to_csv(self.out/f'{prefix}_reliability.csv',index=False)
        # median across repeats/slides within patient, then across patients; not an accuracy ceiling.
        summary=data.groupby(['patient','scale_um','endpoint']).split_half_spearman.median().reset_index().groupby(['scale_um','endpoint']).split_half_spearman.agg(['median','count']).reset_index()
        summary.to_csv(self.out/f'{prefix}_reliability_summary.csv',index=False)
        return summary.to_dict('records')

    def report(self,frame,prefix,development_reliability=None,external_reliability=None):
        keys=['slide','scale_um','grid_x','grid_y','endpoint','variant']
        if frame.duplicated(keys).any(): raise ValueError('Duplicate regional predictions')
        frame.to_csv(self.out/f'{prefix}_predictions.csv.gz',index=False,compression='gzip')
        if frame.actual.notna().sum()==0: return
        # Require a common observed support across the four core views and median; preserve all predictions separately.
        required=['median','geometry','local','neighbors','joint']
        base=frame[frame.variant.isin(required)].dropna(subset=['actual','predicted']); index=['patient','slide','scale_um','grid_x','grid_y','endpoint']
        support=base.groupby(index).variant.nunique(); support=support[support==len(required)].reset_index()[index]
        scored=frame.merge(support,on=index,how='inner').dropna(subset=['actual','predicted']); scored['error']=(scored.actual-scored.predicted).abs()
        # Fail rather than compare methods evaluated on different regions.
        for variant in frame.variant.unique():
            n=int((scored.variant==variant).sum())
            if n!=len(support): raise ValueError(f'{variant}: scored {n} regions, expected {len(support)}')
        self.spatial_report(scored,prefix)
        metrics=scored.groupby(['patient','scale_um','endpoint','variant']).agg(mae=('error','mean'),n=('error','size')).reset_index(); metrics.to_csv(self.out/f'{prefix}_patient_metrics.csv',index=False)
        summary=metrics.groupby(['scale_um','endpoint','variant']).agg(patients=('patient','nunique'),mean_mae=('mae','mean')).reset_index(); summary.to_csv(self.out/f'{prefix}_summary.csv',index=False)
        rng=np.random.default_rng(self.cfg['seed']); rows=[]
        for (scale,endpoint),d in metrics.groupby(['scale_um','endpoint']):
            p=d.pivot(index='patient',columns='variant',values='mae').dropna(subset=required)
            if len(p)<2: continue
            contrasts={'local_shapley':.5*(p.geometry-p.local+p.neighbors-p.joint),'neighbor_shapley':.5*(p.geometry-p.neighbors+p.local-p.joint),'total_gain':p.geometry-p.joint,'median_gain':p['median']-p.joint,'conditional_context':p.local-p.joint}
            if 'boosted' in p: contrasts['boosted_minus_joint']=p.boosted-p.joint
            if 'shifted' in p: contrasts['shifted_minus_joint']=p.shifted-p.joint
            if {'boosted_geometry','boosted_local','boosted_neighbors','boosted'}<=set(p):
                contrasts.update(boosted_local_gain=p.boosted_geometry-p.boosted_local,
                    boosted_context_gain=p.boosted_local-p.boosted,
                    boosted_joint_gain=p.boosted_geometry-p.boosted,
                    boosted_neighbor_gain=p.boosted_geometry-p.boosted_neighbors,
                    boosted_median_gain=p['median']-p.boosted)
            if 'boosted_shifted' in p and 'boosted' in p:
                contrasts['boosted_shifted_gain']=p.boosted_shifted-p.boosted
            if {'boosted_composition','boosted_composition_local','boosted_composition_joint'}<=set(p):
                contrasts.update(boosted_beyond_composition_local=p.boosted_composition-p.boosted_composition_local,
                    boosted_beyond_composition_context=p.boosted_composition_local-p.boosted_composition_joint)
            for label,base,aug in [('nuclear_vs_geometry','boosted_geometry','boosted_nuclear'),('nuclear_increment','boosted_local','boosted_local_nuclear'),('local_nuclear_vs_geometry','boosted_geometry','boosted_local_nuclear'),('nuclear_beyond_composition','boosted_composition_local','boosted_composition_local_nuclear')]:
                if {base,aug}<=set(p): contrasts[label]=p[base]-p[aug]
            for label,base,aug in [('annotation_availability_gain','boosted_geometry','boosted_composition_availability'),('labels_beyond_availability','boosted_composition_availability','boosted_composition'),('local_beyond_availability','boosted_composition_availability','boosted_composition_availability_local'),('local_beyond_partial_composition','boosted_composition','boosted_composition_local'),('combined_beyond_partial_composition','boosted_composition','boosted_composition_local_nuclear'),('nuclear_beyond_availability_local','boosted_composition_availability_local','boosted_composition_availability_local_nuclear')]:
                if {base,aug}<=set(p): contrasts[label]=p[base]-p[aug]
            if {'composition','composition_local','composition_joint'}<=set(p):
                contrasts['beyond_composition_local']=p.composition-p.composition_local; contrasts['beyond_composition_context']=p.composition_local-p.composition_joint
            for name,v in contrasts.items():
                v=v.dropna(); n=len(v)
                if n<2: continue
                draws=rng.choice(v.to_numpy(),(self.settings['bootstrap'],n),replace=True).mean(1); lo,hi=np.quantile(draws,[.025,.975]); rows.append(dict(scale_um=scale,endpoint=endpoint,contrast=name,patients=n,gain=v.mean(),low=lo,high=hi,interval='descriptive_patient_bootstrap',median_gain=float(v.median()),patients_above_margin=int((v>self.settings['minimum_gain']).sum()),sign_p=float(binomtest(int((v>self.settings['minimum_gain']).sum()),n,.5,alternative='greater').pvalue) if prefix=='external' else np.nan))
        contrasts=pd.DataFrame(rows)
        if prefix=='external' and not contrasts.empty:
            # Holm over the full exploratory family; sign test targets median patient gain, not mean gain.
            pvals=contrasts.sign_p.to_numpy(); order=np.argsort(pvals); adjusted=np.empty(len(order)); adjusted[order]=np.minimum(1,np.maximum.accumulate(pvals[order]*(len(order)-np.arange(len(order)))))
            contrasts['holm_sign_p']=adjusted
        contrasts.to_csv(self.out/f'{prefix}_recoverability.csv',index=False)
        log(f'[report] {prefix}: rows={len(frame)}, common_support={len(support)}, patients={metrics.patient.nunique()}, contrasts={len(contrasts)}')
        if development_reliability is not None and not contrasts.empty:
            self.evidence(contrasts,development_reliability,external_reliability or [])

    def spatial_report(self,scored,prefix):
        # Descriptive within-slide concordance: no region-level significance tests.
        rows=[]
        for key,d in scored.groupby(['patient','slide','scale_um','endpoint','variant'],sort=True):
            y=d.actual.to_numpy(); z=d.predicted.to_numpy()
            rho=float(spearmanr(y,z).statistic) if len(y)>2 and np.ptp(y)>0 and np.ptp(z)>0 else np.nan
            rows.append(dict(zip(['patient','slide','scale_um','endpoint','variant'],key),
                n=len(y),spearman=rho,actual_median=float(np.median(y)),predicted_median=float(np.median(z)),
                actual_iqr=float(np.quantile(y,.75)-np.quantile(y,.25)),predicted_iqr=float(np.quantile(z,.75)-np.quantile(z,.25)),
                median_bias=float(np.median(z-y)),
                centered_mae_diagnostic=float(np.abs((y-np.median(y))-(z-np.median(z))).mean()),
                measured_positive_fraction=float((y>0).mean())))
        d=pd.DataFrame(rows); d.to_csv(self.out/f'{prefix}_spatial_slide_metrics.csv',index=False)
        # Equal slide weights within each patient, then equal patient weights in the summary.
        cols=['spearman','actual_iqr','predicted_iqr','median_bias','centered_mae_diagnostic','measured_positive_fraction']
        p=d.groupby(['patient','scale_um','endpoint','variant'])[cols].mean().reset_index()
        p.to_csv(self.out/f'{prefix}_spatial_patient_metrics.csv',index=False)
        summary=p.groupby(['scale_um','endpoint','variant']).agg(patients=('patient','nunique'),
            defined_rank_patients=('spearman','count'),median_rank=('spearman','median'),
            mean_centered_mae=('centered_mae_diagnostic','mean'),mean_actual_iqr=('actual_iqr','mean'),
            mean_predicted_iqr=('predicted_iqr','mean')).reset_index()
        summary.to_csv(self.out/f'{prefix}_spatial_summary.csv',index=False)
        log(f'[spatial] {prefix}: {len(d)} slide rows, {len(p)} patient rows; constant predictions have undefined rank correlation')

    def evidence(self,contrasts,reliability,external_reliability):
        rel={(r['scale_um'],r['endpoint']):r for r in reliability}; ext={(r['scale_um'],r['endpoint']):r for r in external_reliability}; rows=[]
        for (scale,endpoint),d in contrasts.groupby(['scale_um','endpoint']):
            r=rel.get((scale,endpoint),{}); q=r.get('median'); n=r.get('count',0); er=ext.get((scale,endpoint),{}); eq=er.get('median'); en=er.get('count',0); c=d.set_index('contrast'); minimum=self.settings['minimum_external_patients']; margin=self.settings['minimum_gain']
            if q is None or not np.isfinite(q) or n<minimum or q<self.settings['minimum_reliability']: status='insufficient_measurement_evidence'
            elif eq is None or not np.isfinite(eq) or en<minimum or eq<self.settings['minimum_reliability']: status='insufficient_external_measurement_evidence'
            elif 'total_gain' not in c.index or 'median_gain' not in c.index or min(c.loc['total_gain','patients'],c.loc['median_gain','patients'])<minimum: status='insufficient_external_patients'
            elif c.loc['total_gain','low']>margin and c.loc['median_gain','low']>margin: status='descriptive_gain_supported'
            elif c.loc['total_gain','high']<margin: status='gain_below_margin_for_tested_models'
            else: status='inconclusive'
            rows.append(dict(scale_um=scale,endpoint=endpoint,development_reliability=q,development_reliability_patients=n,external_reliability=eq,external_reliability_patients=en,status=status,synthetic=self.cfg['synthetic'],claim='exploratory; not confirmatory or a clinical gate'))
        pd.DataFrame(rows).to_csv(self.out/'evidence_atlas.csv',index=False)
        log(f'[atlas] {len(rows)} endpoint-scale decisions; exploratory only, no automatic clinical release')

    def run(self,manifest):
        regions=RegionBuilder(self.cfg,self.registry).load(manifest); patients=np.array(sorted({r.patient for r in regions})); folds=self.settings['folds']
        if folds<2 or len(patients)<folds or len(patients)-int(np.ceil(len(patients)/folds))<3: raise ValueError('Insufficient independent patients')
        variants=list(self.settings['variants']); required={'median','geometry','local','neighbors','joint'}
        if not required<=set(variants): raise ValueError('All five core views required')
        if any(information_view(v).startswith('composition') for v in variants) and any(r.composition is None for r in regions):
            if self.settings.get('require_composition'): raise ValueError('Reviewed composition required; at least one slide lacks labels')
            log('[composition] omitted: reviewed cell labels missing'); variants=[v for v in variants if not information_view(v).startswith('composition')]
        frames=[]; splits=[]
        for fold,(tr,te) in enumerate(KFold(folds,shuffle=True,random_state=self.cfg['seed']).split(patients)):
            fit=[r for r in regions if r.patient in patients[tr]]; test=[r for r in regions if r.patient in patients[te]]
            splits.append(dict(fold=fold,fit=patients[tr].tolist(),test=patients[te].tolist())); log(f'[fold] {fold}: fit={len(tr)}, heldout={len(te)} patients')
            models={s:self.fit(fit,s,variants) for s in self.settings['scales_um']}; frames.append(self.predict(test,models,fold))
        write_json(self.out/'folds.json',splits); self.report(pd.concat(frames,ignore_index=True),'oof'); rel=self.reliability(regions,'development')
        # Prespecified all-view models trained once; no external model/scale selection or calibration.
        models={s:self.fit(regions,s,variants) for s in self.settings['scales_um']}; path=self.out/'regional.joblib'
        joblib.dump(dict(config=self.cfg,registry=self.registry.spec,models=models,patients=patients.tolist(),slides=sorted({r.slide for r in regions}),reliability=rel),path)
        write_json(self.out/'checkpoint.json',dict(sha256=digest(path),variants=variants,scales=self.settings['scales_um'],patients=patients.tolist(),manifest_sha256=digest(manifest),uncertainty='none; external intervals are descriptive'))
        log(f'[checkpoint] locked {len(models)} scales, {len(variants)} variants; sha256={digest(path)}')

    @classmethod
    def locked(cls,cfg,manifest,checkpoint,out,measured):
        from marrow.biology.programs import ProgramRegistry
        # joblib deserialization is safe only for trusted locally generated artifacts.
        ck=joblib.load(checkpoint)
        if bool(cfg['synthetic'])!=bool(ck['config']['synthetic']): raise ValueError('Human/synthetic checkpoint mismatch')
        study=cls(ck['config'],ProgramRegistry(ck['registry']),out); regions=RegionBuilder(study.cfg,study.registry).load(manifest,measured)
        if measured and (set(ck['patients'])&{r.patient for r in regions} or set(ck['slides'])&{r.slide for r in regions}): raise ValueError('External patient or slide overlaps development')
        external_rel=study.reliability(regions,'external') if measured else None
        frame=study.predict(regions,ck['models'],-1,measured); study.report(frame,'external' if measured else 'image_only',ck['reliability'] if measured else None,external_rel)
        log(f'[locked] checkpoint sha256={digest(checkpoint)}, measured={measured}, no fitting')
