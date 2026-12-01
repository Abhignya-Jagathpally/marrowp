"""Validate frozen outputs and produce the final descriptive evidence atlas (no model fitting)."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.collections import PolyCollection
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'evidence/phase10'; D=ROOT/'evidence/phase9d'; H=ROOT/'evidence/historical'; OUT=ROOT/'reports/final'
E=['MZB1','IRF4','SLAMF7','TNFRSF17']; V=['image_signal','image_texture','image_embedding','image_context','assay_geometry','assay_geometry_texture','assay_geometry_embedding']; LABEL=['Signal','Texture','Embedding','Context','Assay geometry','Geometry + texture','Geometry + embedding']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(a,b,keys):
    a=a.sort_values(keys).reset_index(drop=True); b=b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=1e-10,rtol=0)
def main():
    audit=json.loads((P/'audit.json').read_text()); lock=json.loads((ROOT/'evidence/frozen_grid/lock.json').read_text())
    assert audit['frozen_hashes']==lock
    for f,h in lock.items(): assert sha(ROOT/f)==h,f
    for f,h in audit['outputs'].items(): assert sha(P/f)==h,f
    r=pd.read_csv(P/'region_counts.csv.gz'); f=pd.read_csv(ROOT/'evidence/frozen_grid/support.csv.gz'); keys=['slide','patient','grid_x','grid_y','endpoint']
    assert len(r)==30832 and not r.duplicated(keys).any() and set(r.endpoint)==set(E)
    assert (r[['depth','target_transcripts']]>=0).all().all() and np.equal(r[['depth','target_transcripts']],np.floor(r[['depth','target_transcripts']])).all().all()
    assert (r.target_transcripts<=r.depth).all()
    compare(r[f.columns],f,keys)
    y=np.log1p(1e4*r.target_transcripts/r.depth.replace(0,np.nan)); assert np.allclose(y,r.actual,rtol=0,atol=1e-12,equal_nan=True)
    assert r.groupby(keys[:-1]).depth.nunique().eq(1).all()
    spec=pd.read_csv(P/'specimen_reliability.csv'); reps=pd.read_csv(P/'split_repeats.csv'); tv=pd.read_csv(P/'target_verification.csv'); atlas=pd.read_csv(P/'matched_atlas.csv')
    assert len(reps)==400 and not reps.duplicated(['slide','endpoint','repeat']).any() and reps.groupby(['slide','endpoint']).size().eq(10).all() and set(reps.repeat)==set(range(10))
    assert reps.split_spearman.between(-1,1).all() and reps.split_mae.ge(0).all() and reps.both_halves_measured.le(reps.full_measured).all()
    m=[]; sens=[]
    for i,(slide,z) in enumerate(r.groupby('slide')):
        wide=z.pivot(index=['grid_x','grid_y'],columns='endpoint',values='target_transcripts').reindex(columns=E); dep=z[z.endpoint==E[0]].set_index(['grid_x','grid_y']).depth.reindex(wide.index).to_numpy(dtype=int); c=wide.to_numpy(dtype=int); other=dep-c.sum(1); assert (other>=0).all()
        # Independent Monte Carlo sensitivity: the sum of independent Binomial(n_g, .5) over unreported genes is Binomial(sum n_g, .5).
        # This reproduces the joint distribution of the four scores, not the original random sequence.
        rng=np.random.default_rng(np.random.SeedSequence([2026,i])); draws=[]; pool=np.column_stack([c,other]);
        for k in range(100):
            a=rng.binomial(pool,.5); b=pool-a; da=a.sum(1); db=b.sum(1); ok=(da>0)&(db>0); aa=np.log1p(1e4*a[ok,:4]/da[ok,None]); bb=np.log1p(1e4*b[ok,:4]/db[ok,None]); draws.append([spearmanr(aa[:,j],bb[:,j]).statistic for j in range(4)])
        patient=z.patient.iloc[0]; v=tv[tv.slide==slide].iloc[0]; assert v.regions==len(dep) and v.measured==(dep>0).sum() and v.missing==(dep==0).sum()
        for j,e in enumerate(E):
            rr=reps[(reps.slide==slide)&(reps.endpoint==e)]; obs=z[(z.endpoint==e)&(z.depth>0)].actual
            assert rr.full_regions.eq(len(dep)).all() and rr.full_measured.eq((dep>0).sum()).all()
            m.append(dict(slide=slide,patient=patient,endpoint=e,regions=len(dep),measured=len(obs),missing=len(dep)-len(obs),median_depth=np.median(dep[dep>0]),detected_regions=(c[:,j]>0).sum(),transcripts=c[:,j].sum(),observed_iqr=obs.quantile(.75)-obs.quantile(.25),valid_repeats=rr.split_spearman.count(),median_split_support=rr.both_halves_measured.median(),median_split_spearman=rr.split_spearman.median(),median_split_mae=rr.split_mae.median()))
            sens.append(dict(slide=slide,endpoint=e,original_10_repeat_median=rr.split_spearman.median(),independent_100_repeat_median=np.median(np.array(draws)[:,j])))
    m=pd.DataFrame(m); compare(m[spec.columns],spec,['slide','endpoint']); s=m.groupby('endpoint').agg(specimens=('slide','nunique'),median_split_spearman=('median_split_spearman','median'),min_split_spearman=('median_split_spearman','min'),valid_specimens=('median_split_spearman','count'),median_split_mae=('median_split_mae','median'),median_depth=('median_depth','median')).reset_index(); s['specimens_rho_ge_0_5']=s.endpoint.map(m.assign(g=m.median_split_spearman.ge(.5)).groupby('endpoint').g.sum()); compare(s,pd.read_csv(P/'endpoint_reliability.csv'),['endpoint'])
    expected=pd.read_csv(D/'specimen_metrics.csv').merge(m[['patient','endpoint','median_split_spearman','valid_repeats','median_split_mae','median_split_support']],on=['patient','endpoint'],validate='many_to_one'); compare(expected[atlas.columns],atlas,['patient','endpoint','variant']); assert len(atlas)==320
    prov={x['slide']:x for x in json.loads((ROOT/'evidence/frozen_grid/phase9c_development.json').read_text())['provenance']}
    for v in tv.itertuples(): assert v.matrix_sha256==prov[v.slide]['matrix_sha256'] and v.cells_sha256==prov[v.slide]['cells_sha256']
    sens=pd.DataFrame(sens); sens.to_csv(OUT/'split_sensitivity.csv',index=False); s=s.merge(sens.groupby('endpoint').independent_100_repeat_median.median().rename('sensitivity_100_repeats'),on='endpoint'); s.to_csv(OUT/'endpoint_reliability_verified.csv',index=False)
    a=pd.read_csv(D/'endpoint_metrics.csv').merge(s,on='endpoint',validate='many_to_one'); a.to_csv(OUT/'final_atlas.csv',index=False)
    assert len(a)==32 and (a[a.variant!='median'].absolute_gain<0).all() and (a[a.variant!='median'].centered_gain<0).all()
    v=a[a.variant!='median']; result=dict(phase10_output_hashes=len(audit['outputs']),frozen_hashes=len(lock),regions=len(r)//4,measured=int((r.depth>0).sum()//4),missing=int((r.depth==0).sum()//4),max_recomputed_target_difference=float(np.nanmax(np.abs(y-r.actual))),specimen_summary_records=len(m),split_summary_records=len(reps),joined_records=len(atlas),negative_absolute_combinations=int((v.absolute_gain<0).sum()),negative_centered_combinations=int((v.centered_gain<0).sum()),positive_alignment=int(v.positive_alignment.sum()),max_sensitivity_specimen_difference=float((sens.original_10_repeat_median-sens.independent_100_repeat_median).abs().max()),scope='Counts, target transforms, summary and joins independently checked; raw 336-gene matrix and exact original random draws not available. Independent five-category binomial sensitivity uses same sampling distribution.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n'); print('[verified]',json.dumps(result),flush=True)
    # Figure 1: matched reliability and sensitivity across all specimens.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    fig,ax=plt.subplots(figsize=(7.5,4.6)); rng=np.random.default_rng(7)
    for i,e in enumerate(E):
        z=m[m.endpoint==e].median_split_spearman; ax.scatter(np.full(len(z),i)+rng.uniform(-.11,.11,len(z)),z,color='#557A95',alpha=.8,s=30); ax.plot([i-.25,i+.25],[z.median()]*2,color='#16374C',lw=3); ss=s.set_index('endpoint').loc[e,'sensitivity_100_repeats']; ax.scatter(i+.30,ss,marker='D',color='#B46739',s=32)
    ax.axhline(.5,ls='--',color='.5',lw=1); ax.set(xticks=range(4),xticklabels=E,ylim=(0,1),ylabel='Split-half Spearman correlation',title='Technical repeatability on frozen image-selected regions'); ax.text(.01,.02,'Dots: ten specimens | bars: medians | diamonds: independent 100-split sensitivity',transform=ax.transAxes,fontsize=8); fig.tight_layout(); fig.savefig(OUT/'figure1_reliability.png',dpi=300); fig.savefig(OUT/'figure1_reliability.svg'); plt.close(fig)
    # Figure 2: every variant, three estimands; separate scales, no cross-metric aggregation.
    fig,axs=plt.subplots(1,3,figsize=(11.4,4.8),layout='constrained');
    for ax,col,title in zip(axs,['absolute_gain','centered_gain','median_rho_alignment_gain'],['Absolute MAE gain','Centered MAE gain','Spatial alignment gain (ρ)']):
        p=a.pivot(index='variant',columns='endpoint',values=col).loc[V,E]; arr=p.to_numpy(); lim=max(abs(arr).max(),.01); im=ax.imshow(arr,cmap='RdBu',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto'); ax.set_xticks(range(4),E,rotation=45,ha='right'); ax.set_yticks(range(7),LABEL if ax==axs[0] else ['']*7); ax.set_title(title,fontsize=10); 
        for i in range(7):
            for j in range(4): ax.text(j,i,f'{arr[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(arr[i,j])/lim>.65 else '#222')
        fig.colorbar(im,ax=ax,shrink=.62,pad=.03)
    fig.suptitle('Quantitative prediction versus spatial correspondence (positive favors model/alignment)',fontsize=12); fig.savefig(OUT/'figure2_atlas.png',dpi=300); fig.savefig(OUT/'figure2_atlas.svg'); plt.close(fig)
    # Figure 3: actual measured/predicted maps, two pre-existing pilot specimens, no best-case selection.
    chunks=[pd.read_csv(p) for p in sorted((D/'diagnostic_source/compact_predictions').glob('*.csv.gz'))]; q=pd.concat(chunks,ignore_index=True); q=q[(q.endpoint=='MZB1')&q.slide.isin(['GSM9035029','GSM9035032'])];
    fig,axs=plt.subplots(2,3,figsize=(10,6.4),layout='constrained');
    for i,(sl,z) in enumerate(q.groupby('slide')):
        for j,(col,title) in enumerate([('actual','Measured MZB1'),('image_texture','Image texture'),('image_embedding','Learned embedding')]):
            ax=axs[i,j]; zz=z[z.depth>0]; xy=zz[['grid_x','grid_y']].to_numpy(); corners=xy[:,None,:]+np.array([[0,0],[1,0],[1,1],[0,1]])[None,:,:]; pc=PolyCollection(corners*128/1000,array=zz[col].to_numpy(),cmap='viridis',clim=(0, np.log1p(1e4)),edgecolors='none'); ax.add_collection(pc); ax.autoscale(); ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_title(('MM-1' if i==0 else 'MM-4')+' | '+title,fontsize=9); ax.set_xlabel('Grid-relative x (mm)');
            if j==0: ax.set_ylabel('Grid-relative y (mm)')
        fig.colorbar(pc,ax=axs[i,:],shrink=.75,label='log1p(normalized abundance)')
    fig.suptitle('Measured versus out-of-fold predicted molecular maps\nPreviously selected pilot specimens; common abundance scale',fontsize=12); fig.savefig(OUT/'figure3_spatial_maps.png',dpi=300); fig.savefig(OUT/'figure3_spatial_maps.svg'); plt.close(fig)
    print('[report] final_atlas.csv, 3 figures, split sensitivity, verification.json',flush=True)
if __name__=='__main__': main()
