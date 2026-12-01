#!/usr/bin/env python3
"""GSE9782 trial-held-out clinical nonresponse signature. No spatial transfer claim."""
import argparse, csv, gzip, hashlib, json, re, urllib.request, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, mannwhitneyu
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

PLATFORMS=('GPL96','GPL97')
TRAIN=(24,25,40); TEST=39
SEED=20261130

def log(s): print(s,flush=True)
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def get(p,local):
    if p.exists(): return
    if local: raise FileNotFoundError(p)
    platform=p.name.split('.')[0]; tmp=p.with_suffix('.part')
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/{platform}/soft/{platform}_family.soft.gz'
    try:
        with urllib.request.urlopen(url,timeout=90) as src,tmp.open('wb') as dst:
            n=0
            for b in iter(lambda:src.read(1024*1024),b''): dst.write(b); n+=len(b)
            if src.headers.get('Content-Length') and n!=int(src.headers['Content-Length']): raise ValueError('short download')
        os.replace(tmp,p); log(f'[download] {platform} bytes={n}')
    finally: tmp.unlink(missing_ok=True)

def platform_map(p,universe):
    result={}; started=False; ended=False; header=None; seen=set()
    with gzip.open(p,'rt',encoding='utf-8-sig',errors='strict') as f:
        for line in f:
            line=line.rstrip('\r\n')
            if line=='!platform_table_begin': started=True; continue
            if line=='!platform_table_end': ended=True; started=False; continue
            if not started: continue
            r=next(csv.reader([line],delimiter='\t',quoting=csv.QUOTE_NONE))
            if header is None:
                header=r; i=header.index('ID'); j=header.index('Gene Symbol'); continue
            if len(r)<=max(i,j): raise ValueError('short annotation row')
            probe=r[i].strip(); symbol=r[j].strip()
            if probe in seen: raise ValueError('duplicate platform probe')
            seen.add(probe)
            # conservative: single symbol and ordinary _at probe, no shared/x probes
            if re.fullmatch(r'\d+_at',probe) and symbol in universe: result[probe]=symbol
    if not ended or not result: raise ValueError(f'empty/incomplete platform mapping {p}')
    log(f'[mapping] {p.name}: platform probes={len(seen)} retained={len(result)} genes={len(set(result.values()))}')
    return result

def matrix_path(raw,p): return raw/f'GSE9782-{p}_series_matrix.txt.gz'
def audit_inputs(raw,audit):
    meta=pd.read_csv(audit/'array_metadata.csv',dtype=str,keep_default_na=False)
    report=json.loads((audit/'audit.json').read_text())
    hashes={p:digest(matrix_path(raw,p)) for p in PLATFORMS}
    if hashes!={x['platform']:x['sha256'] for x in report['files']}: raise ValueError('raw matrix SHA differs from Phase 6A')
    if meta.gsm.duplicated().any(): raise ValueError('duplicate GSM')
    for title,g in meta.groupby('sample_title'):
        if sorted(g.platform)!=list(PLATFORMS) or any(g[k].nunique()!=1 for k in ['treatment','studycode','pgx_response','pgx_responder']): raise ValueError(f'linkage conflict {title}')
    a=meta.drop_duplicates('sample_title').set_index('sample_title').sort_index(); a['studycode']=a.studycode.astype(int)
    expected={'CR':'R','PR':'R','MR':'R','NC':'NR','PD':'NR','IE':'IE'}
    if not all(expected.get(r.pgx_response)==r.pgx_responder for r in a.itertuples()): raise ValueError('response definition mismatch')
    if not set(a.studycode)<=set((*TRAIN,TEST)) or not set(a.treatment)<= {'PS341','Dex'}: raise ValueError('unexpected clinical metadata')
    return meta,a,hashes

def review(path,a):
    r=pd.read_csv(path,dtype=str,keep_default_na=False)
    if r.sample_title.duplicated().any() or set(r.sample_title)!=set(a.index): raise ValueError('review must cover all sample titles exactly')
    r=r.set_index('sample_title').loc[a.index]
    if any((r[k].str.strip()=='').any() for k in ['patient_id','identity_source','reviewer']) or not (r.approved=='yes').all(): raise ValueError('explicit patient review required')
    if r.patient_id.duplicated().any(): raise ValueError('repeat patients need an explicit revised grouping design, not this one-sample-per-patient workflow')
    return r

def read_selected(path, mapping, gsm_to_title):
    data={}; table=False; ended=False; columns=None; seen=set()
    with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as f:
        for line in f:
            line=line.rstrip('\r\n')
            if line=='!series_matrix_table_begin': table=True; continue
            if line=='!series_matrix_table_end': table=False; ended=True; continue
            if not table: continue
            row=next(csv.reader([line],delimiter='\t'))
            if columns is None:
                if row[0]!='ID_REF' or len(set(row[1:]))!=len(row)-1 or not set(gsm_to_title)<=set(row[1:]): raise ValueError('bad GSM header')
                columns=[(i,gsm_to_title[g]) for i,g in enumerate(row[1:],1) if g in gsm_to_title]; ncol=len(row); continue
            if len(row)!=ncol or row[0] in seen: raise ValueError('ragged or duplicated matrix')
            seen.add(row[0]); probe=row[0]
            if probe not in mapping: continue
            v=np.array([float(row[i]) for i,_ in columns]);
            if not np.isfinite(v).all() or (v<0).any(): raise ValueError('invalid MAS5 intensity')
            data[probe]=pd.Series(np.log2(1+v),index=[t for _,t in columns])
    if not ended or not data: raise ValueError('missing expression table')
    log(f'[expression] {path.name}: probes read={len(seen)} mapped={len(data)} selected samples={len(columns)}')
    return pd.DataFrame(data)

def expression(raw,meta,titles,mapping,genes=None):
    blocks=[]
    for p in PLATFORMS:
        m=meta[(meta.platform==p)&meta.sample_title.isin(titles)]; mp=mapping[p]
        v=read_selected(matrix_path(raw,p),mp,dict(zip(m.gsm,m.sample_title)))
        v.columns=[mp[c] for c in v.columns]; blocks.append(v.loc[titles])
    v=pd.concat(blocks,axis=1).T.groupby(level=0).median().T
    if genes is not None:
        if set(v.columns)!=set(genes): raise ValueError('frozen feature universe changed')
        v=v[genes]
    if v.shape[1]<20 or not np.isfinite(v.to_numpy()).all(): raise ValueError('too few genes or invalid matrix')
    ranks=rankdata(v.to_numpy(),method='average',axis=1)/(v.shape[1]+1)
    log(f'[transform] log2 probe median={v.shape}; within-sample ranks={ranks.shape}; zero expression values={(v==0).sum().sum()}')
    return ranks,list(v.columns)

def model(c,l1):
    return LogisticRegression(penalty='elasticnet',solver='saga',C=c,l1_ratio=l1,max_iter=20000,tol=1e-5,random_state=SEED)
def select_model(X,y,study):
    rows=[]
    # Tune on the two larger development trials only; 024 added at final fit.
    for c in [.03,.1,.3,1.,3.,10.]:
        for l1 in [.25,.75]:
            auc=[]
            for val in (25,40):
                tr=study==({25:40,40:25}[val]); te=study==val
                m=model(c,l1).fit(X[tr],y[tr]);
                if m.n_iter_.max()>=m.max_iter: raise RuntimeError('inner solver did not converge')
                auc.append(roc_auc_score(y[te],m.decision_function(X[te])))
            rows.append(dict(C=c,l1_ratio=l1,auc25=auc[0],auc40=auc[1],mean_auc=float(np.mean(auc))))
    rows.sort(key=lambda z:(-z['mean_auc'],z['C'],-z['l1_ratio'])); b=rows[0]
    m=model(b['C'],b['l1_ratio']).fit(X,y)
    if m.n_iter_.max()>=m.max_iter: raise RuntimeError('final solver did not converge')
    return m,rows

def metrics(y,score,baseline):
    p=expit(score); pos=score[y==1]; neg=score[y==0]; auc=roc_auc_score(y,score)
    if len(pos)<2 or len(neg)<2: raise ValueError('insufficient classes')
    rng=np.random.default_rng(SEED); bs=[]
    for _ in range(2000):
        a=rng.choice(pos,len(pos)); b=rng.choice(neg,len(neg)); bs.append(float(( (a[:,None]>b).mean()+.5*(a[:,None]==b).mean())))
    return dict(n=len(y),nonresponders=int(sum(y)),auroc=float(auc),auc_ci95=[float(x) for x in np.quantile(bs,[.025,.975])],p_auc_gt_half=float(mannwhitneyu(pos,neg,alternative='greater',method='asymptotic').pvalue),average_precision=float(average_precision_score(y,p)),prevalence=float(np.mean(y)),brier=float(brier_score_loss(y,p)),baseline_brier=float(brier_score_loss(y,np.full(len(y),baseline))))

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('mode',choices=['prepare','fit','evaluate']); ap.add_argument('--raw',type=Path,required=True); ap.add_argument('--audit',type=Path,default=Path('runs/drug_gse9782_audit')); ap.add_argument('--out',type=Path,default=Path('runs/drug_signature336')); ap.add_argument('--review',type=Path); ap.add_argument('--local-only',action='store_true'); args=ap.parse_args()
    o=args.out; o.mkdir(parents=True,exist_ok=True); meta,a,hashes=audit_inputs(args.raw,args.audit); log(f'[audit] arrays={len(meta)} titles={len(a)}')
    universe=json.loads(Path(__file__).with_name('shared336_universe.json').read_text()); assert len(universe)==336 and len(set(universe))==336
    if args.mode=='prepare':
        mapping={}; ph={}
        for p in PLATFORMS:
            f=args.raw/f'{p}_family.soft.gz'; get(f,args.local_only); mapping[p]=platform_map(f,set(universe)); ph[p]=digest(f)
        save(o/'mapping.json',dict(mapping=mapping,platform_hashes=ph,universe=universe,raw_hashes=hashes));
        pd.DataFrame([(p,k,v) for p,mp in mapping.items() for k,v in mp.items()],columns=['platform','probe','gene']).to_csv(o/'probe_map.csv',index=False)
        template=o/'patient_review_template.csv'
        if not template.exists(): pd.DataFrame(dict(sample_title=a.index,patient_id='',identity_source='',reviewer='',approved='no')).to_csv(template,index=False)
        log(f'[prepare] mapped genes={len(set(g for m in mapping.values() for g in m.values()))}/336; review template={template}'); return
    if args.review is None: ap.error('--review required for fit/evaluate')
    r=review(args.review,a); frozen=json.loads((o/'mapping.json').read_text()); mapping=frozen['mapping']
    if frozen['raw_hashes']!=hashes or frozen['universe']!=universe: raise ValueError('mapping provenance changed')
    lock=o/'signature.json'; evaluable=a.pgx_responder.isin(['R','NR']); train=a[evaluable&(a.treatment=='PS341')&a.studycode.isin(TRAIN)]; test=a[evaluable&(a.treatment=='PS341')&(a.studycode==TEST)]
    log(f'[split] discovery={len(train)} held-out APEX={len(test)}; unique reviewed patients={r.patient_id.nunique()}')
    if args.mode=='fit':
        if lock.exists(): raise FileExistsError('signature already locked; do not overwrite')
        X,genes=expression(args.raw,meta,list(train.index),mapping); y=(train.pgx_responder=='NR').to_numpy(int); m,rows=select_model(X,y,train.studycode.to_numpy());
        pd.DataFrame(rows).to_csv(o/'development_tuning.csv',index=False)
        s=dict(genes=genes,coefficients=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),positive='clinical nonresponse',transform='median log2(1+MAS5) per gene; average within-sample ranks/(G+1)',train_titles=list(train.index),test_titles=list(test.index),train_prevalence=float(y.mean()),raw_hashes=hashes,mapping_hash=digest(o/'mapping.json'),review_hash=digest(args.review),metadata_hash=digest(args.audit/'array_metadata.csv'),hyperparameters=rows[0],primary='APEX PS341 AUROC > 0.5, one-sided alpha=0.05',seed=SEED,code_sha256=digest(Path(__file__)))
        save(lock,s); log(f'[fit] genes={len(genes)} nonzero={np.count_nonzero(m.coef_)} locked SHA256={digest(lock)}'); return
    if (o/'heldout_metrics.json').exists(): raise FileExistsError('held-out evaluation already exists')
    s=json.loads(lock.read_text());
    if s['code_sha256']!=digest(Path(__file__)) or s['raw_hashes']!=hashes or s['review_hash']!=digest(args.review) or s['mapping_hash']!=digest(o/'mapping.json') or s['metadata_hash']!=digest(args.audit/'array_metadata.csv') or s['train_titles']!=list(train.index) or s['test_titles']!=list(test.index): raise ValueError('lock input mismatch')
    outputs={}; frames=[]
    for name,t in [('APEX_PS341',test),('APEX_Dex_exploratory',a[evaluable&(a.treatment=='Dex')&(a.studycode==TEST)])]:
        X,_=expression(args.raw,meta,list(t.index),mapping,s['genes']); y=(t.pgx_responder=='NR').to_numpy(int); score=X@np.array(s['coefficients'])+s['intercept']; outputs[name]=metrics(y,score,s['train_prevalence']); frames.append(pd.DataFrame(dict(sample_title=t.index,study=name,nonresponse=y,score=score,probability=expit(score))))
    outputs['primary_screen_pass']=bool(outputs['APEX_PS341']['p_auc_gt_half']<.05 and outputs['APEX_PS341']['auroc']>=.65); outputs['signature_sha256']=digest(lock); outputs['interpretation']='Trial-held-out retrospective association, not prospective validation, not causal resistance, and no spatial transfer validation.'
    pd.concat(frames).to_csv(o/'heldout_predictions.csv',index=False); save(o/'heldout_metrics.json',outputs); log(json.dumps(outputs,indent=2))
if __name__=='__main__': main()
