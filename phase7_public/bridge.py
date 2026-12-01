"""Frozen public-data transfer. No signature fitting, no Synapse, no silent gene dropping."""
import argparse, csv, gzip, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, mannwhitneyu

HERE=Path(__file__).resolve().parent
LOCK='f01d3b17c959aed3a35f7d60987bfb84d57b7ceb58ee7e044523c5ec62c987da'

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def log(msg): print(msg,flush=True)

def load_program():
    p=HERE/'locked_program.json'
    if sha(p)!=LOCK: raise ValueError('Locked program hash mismatch')
    d=json.loads(p.read_text()); return d['universe'],pd.Series(d['weights'],dtype=float)

class FrozenScorer:
    def __init__(self, genes, weights):
        self.genes=list(genes); self.weights=weights
        if len(set(genes))!=len(genes) or not set(weights.index)<=set(genes) or not len(weights) or not set(weights)<= {-1,1}: raise ValueError('Invalid program')
    def score(self,m):
        if m.columns.duplicated().any(): raise ValueError('Duplicate sample IDs')
        missing=set(self.genes)-set(m.index); duplicates=m.index[m.index.duplicated()].intersection(self.genes).tolist()
        log(f'[coverage] required={len(self.genes)} missing={len(missing)} ambiguous={len(duplicates)}')
        if missing or duplicates: raise ValueError(f'No silent changes: missing={sorted(missing)} duplicate={duplicates}')
        a=m.loc[self.genes].apply(pd.to_numeric,errors='raise'); v=a.to_numpy()
        if not np.isfinite(v).all() or (v<0).any() or (np.ptp(v,axis=0)==0).any(): raise ValueError('Nonfinite, negative or constant sample')
        r=pd.DataFrame(rankdata(v,axis=0,method='average')/(len(a)+1),index=a.index,columns=a.columns)
        s=r.loc[self.weights.index].mul(self.weights,axis=0).mean()
        rows=pd.DataFrame({'sample_id':s.index,'score':s.values,'ranking_genes_detected':(a>0).sum().values,'program_genes_detected':(a.loc[self.weights.index]>0).sum().values})
        detect=pd.DataFrame({'gene':a.index,'detected_samples':(a>0).sum(axis=1).values,'program_weight':self.weights.reindex(a.index,fill_value=0).values})
        log(f'[score] samples={len(rows)} median={s.median():.6f} range=[{s.min():.6f},{s.max():.6f}] median_detected={(a>0).sum().median()}')
        return rows,detect

def read_matrix(path,study):
    sep=',' if study=='GSE159426' else '\t'; opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',newline='') as f: h=next(csv.reader(f,delimiter=sep))
    if len(h)!=len(set(h)): raise ValueError('Duplicate source headers')
    m=pd.read_csv(path,sep=sep,compression='infer',low_memory=False)
    if study=='GSE148715': m=m.set_index('GeneName').drop(columns=['GeneId','Chromosome','Start'])
    elif study=='GSE159426': m=m.set_index(m.columns[0])
    elif study=='GSE136725': m=m.set_index('gene_symbol').drop(columns=['st_gene_id','gene_id'])
    log(f'[matrix] {study} genes={len(m)} samples={len(m.columns)}')
    return m

def template(study, samples):
    m=pd.read_csv(HERE/f'{study}_samples.csv',dtype=str,keep_default_na=False)
    if study=='GSE148715':
        m['sample_id']=m.description.str.replace(' ','_',regex=False)
        m['geo_patient_label']=m.characteristics.str.extract(r'patient id:\s*(\d+)',expand=False)
        m['linkage_note']=m.title.apply(lambda x:'Possible repeat visit; verify original patient' if x.endswith('-2') or x in ['Patient 14','Patient 11'] else '')
    else:
        m['sample_id']=m.title; m['geo_patient_label']=m.title.str.extract(r'^(MM\d+)',expand=False); m['linkage_note']='Verify pretreatment and author QC'
    if m.sample_id.duplicated().any() or set(m.sample_id)!=set(samples): raise ValueError('GEO to expression header mismatch')
    return m[['sample_id','gsm','title','geo_patient_label','linkage_note']].assign(patient_id='',include='',outcome='',source='',reviewer='',reason='')

def evaluate(scores,review,kind,nperm=9999,nboot=2000):
    required=['sample_id','patient_id','include','outcome','source','reviewer','reason']
    if not set(required)<=set(review): raise ValueError('Incomplete review columns')
    if review.sample_id.duplicated().any() or scores.sample_id.duplicated().any() or set(review.sample_id)!=set(scores.sample_id): raise ValueError('Every scored sample must have one disposition')
    inc=review['include'].str.lower();
    if not inc.isin(['true','false']).all() or review[['source','reviewer']].apply(lambda s:s.str.strip().eq('')).any().any() or review.loc[inc.eq('false'),'reason'].str.strip().eq('').any(): raise ValueError('Review all rows with source, reviewer and exclusion reasons')
    a=review.loc[inc.eq('true')].merge(scores,on='sample_id',validate='one_to_one')
    if a.patient_id.str.strip().eq('').any() or a.patient_id.duplicated().any(): raise ValueError('One verified sample per patient required')
    x=a.score.to_numpy(float); y=pd.to_numeric(a.outcome,errors='raise').to_numpy(float)
    if len(a)<5 or not np.isfinite(y).all() or len(np.unique(y))<2 or np.ptp(x)==0: raise ValueError('Insufficient variation or patient count')
    rng=np.random.default_rng(20261130)
    if kind=='functional':
        if ((y<0)|(y>1)).any(): raise ValueError('Expected reviewed normalized viability AUC in [0,1]')
        rx=rankdata(x); ry=rankdata(y); rx-=rx.mean(); ry-=ry.mean(); denom=np.linalg.norm(rx)*np.linalg.norm(ry); stat=float(rx@ry/denom)
        p=(1+sum(rx@rng.permutation(ry)/denom>=stat-1e-12 for _ in range(nperm)))/(nperm+1)
        vals=[]
        for _ in range(nboot):
            i=rng.integers(len(x),size=len(x))
            if np.ptp(x[i]) and np.ptp(y[i]): vals.append(spearmanr(x[i],y[i]).statistic)
        metric='spearman_rho'; baseline=None
    else:
        if not set(y)=={0,1}: raise ValueError('Clinical outcome: 1=PR/MR poor, 0=CR/VGPR good')
        pos=x[y==1]; neg=x[y==0]; test=mannwhitneyu(pos,neg,alternative='greater'); stat=float(test.statistic/(len(pos)*len(neg))); p=float(test.pvalue)
        vals=[mannwhitneyu(rng.choice(pos,len(pos)),rng.choice(neg,len(neg))).statistic/(len(pos)*len(neg)) for _ in range(nboot)]
        metric='auroc'; baseline=float(y.mean())
    result={'metric':metric,'estimate':stat,'one_sided_p':p,'bootstrap_95':np.quantile(vals,[.025,.975]).tolist(),'bootstrap_valid':len(vals),'n_independent_reviewed_patients':len(a),'n_excluded':len(review)-len(a),'nonresponse_prevalence':baseline,'interpretation':'Exploratory transfer of mixed-replication candidate; no model refitting'}
    return result,a

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    s=sub.add_parser('score'); s.add_argument('--study',choices=['GSE148715','GSE159426','GSE136725'],required=True);s.add_argument('--matrix',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    e=sub.add_parser('evaluate');e.add_argument('--study',choices=['GSE148715','GSE159426'],required=True);e.add_argument('--score-dir',type=Path,required=True);e.add_argument('--review',type=Path,required=True);e.add_argument('--source-table',type=Path,required=True);e.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); genes,w=load_program()
    if a.out.exists(): raise SystemExit('Output exists; preserve prior run')
    if a.mode=='score':
        rows,det=FrozenScorer(genes,w).score(read_matrix(a.matrix,a.study)); rev=template(a.study,rows.sample_id) if a.study!='GSE136725' else None
        a.out.mkdir(parents=True); rows.to_csv(a.out/'scores.csv',index=False);det.to_csv(a.out/'detectability.csv',index=False)
        if rev is not None: rev.to_csv(a.out/'review_template.csv',index=False)
        audit={'study':a.study,'matrix_sha256':sha(a.matrix),'program_sha256':LOCK,'scores_sha256':sha(a.out/'scores.csv'),'n_samples':len(rows),'n_rank_genes':len(genes),'n_program_genes':len(w)}
        (a.out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    else:
        audit=json.loads((a.score_dir/'audit.json').read_text()); path=a.score_dir/'scores.csv'
        if audit['study']!=a.study or audit['program_sha256']!=LOCK or audit['scores_sha256']!=sha(path): raise ValueError('Frozen score provenance mismatch')
        res,rows=evaluate(pd.read_csv(path,dtype={'sample_id':str}),pd.read_csv(a.review,dtype=str,keep_default_na=False),'functional' if a.study=='GSE148715' else 'clinical')
        res.update({'study':a.study,'program_sha256':LOCK,'scores_sha256':sha(path),'review_sha256':sha(a.review),'source_table_sha256':sha(a.source_table),'endpoint':'24h bortezomib normalized viability AUC' if a.study=='GSE148715' else 'PAD/VCD depth of response'})
        a.out.mkdir(parents=True); rows.to_csv(a.out/'reviewed_predictions.csv',index=False);(a.out/'metrics.json').write_text(json.dumps(res,indent=2)+'\n');log(json.dumps(res,indent=2))
if __name__=='__main__': main()
