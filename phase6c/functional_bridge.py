"""Metadata acquisition and locked Phase 6B signature transfer. No model fitting."""
import argparse, hashlib, json, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

LOCK = 'c73a51282c551f4a0f1c47f370fac78ca3dfee38d95921e9d3612278933b0783'
ROOTS = ('syn53254572', 'syn53270590')

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def log(s): print(s,flush=True)

def client():
    import synapseclient
    syn = synapseclient.Synapse()
    syn.login(silent=True)  # configured credentials; never print credentials
    return syn

def inventory(syn, roots):
    rows=[]; seen=set()
    def walk(parent, path):
        if parent in seen: return
        seen.add(parent)
        for x in syn.getChildren(parent, includeTypes=['file','folder','link','table']):
            kind=x['type']; name=x['name']; ident=x['id']; full=path+'/'+name
            rows.append({'id':ident,'type':kind,'path':full,'parent':parent})
            log(f'[inventory] {ident} {kind} {full}')
            if kind.lower().endswith('folder'): walk(ident,full)
    for r in roots: walk(r,r)
    return rows

def frozen_scores(expression, sig):
    genes=sig['genes']; coef=np.asarray(sig['coefficients'],float)
    if len(genes)!=len(set(genes)) or coef.shape!=(len(genes),) or not np.isfinite(coef).all(): raise ValueError('Invalid signature')
    if expression.index.has_duplicates or expression.columns.has_duplicates: raise ValueError('Duplicate gene or sample identifiers')
    missing=sorted(set(genes)-set(expression.index))
    if missing: raise ValueError(f'Missing {len(missing)} required ranking genes: {missing}; no dropping or imputation')
    x=expression.loc[genes].T.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x<0).any(): raise ValueError('Expected nonnegative unlogged expression')
    ranks=rankdata(x,method='average',axis=1)/(len(genes)+1)
    return pd.Series(ranks@coef+float(sig['intercept']),index=expression.columns), (x==0).sum(axis=1)

def validate_table(t):
    required=['sample_id','patient_id','drug','response_auc','source','approved']
    if any(c not in t for c in required): raise ValueError(f'Required columns: {required}')
    if t[required].isna().any().any() or any(t[c].astype(str).str.strip().eq('').any() for c in required): raise ValueError('Missing linkage, response or review fields')
    if not t.approved.astype(str).str.lower().eq('yes').all(): raise ValueError('All rows must be reviewed')
    if not t.drug.str.strip().str.lower().eq('bortezomib').all(): raise ValueError('Only single-agent bortezomib is eligible')
    if t.sample_id.duplicated().any() or t.patient_id.duplicated().any(): raise ValueError('Require one prespecified sample per independent patient, no outcome-driven selection')
    y=pd.to_numeric(t.response_auc,errors='raise').to_numpy(float)
    if not np.isfinite(y).all(): raise ValueError('Nonfinite response')
    return y

def infer(x,y,seed=20261130,nperm=9999,nboot=2000):
    if len(x)<5: raise ValueError('At least five independent patients needed for exploratory assessment')
    def standard_rank(z):
        r=rankdata(z).astype(float); r-=r.mean(); norm=np.linalg.norm(r)
        return r/norm if norm>0 else None
    a,b=standard_rank(x),standard_rank(y)
    if a is None or b is None: raise ValueError('Constant score or outcome')
    rho=float(a@b); rng=np.random.default_rng(seed)
    ge=sum(float(a@rng.permutation(b))>=rho-1e-12 for _ in range(nperm))
    boot=[]
    for _ in range(nboot):
        i=rng.integers(0,len(x),len(x)); c,d=standard_rank(x[i]),standard_rank(y[i])
        if c is not None and d is not None: boot.append(float(c@d))
    return {'n':len(x),'spearman':rho,'p_one_sided_permutation':(ge+1)/(nperm+1),'permutations':nperm,'bootstrap_valid':len(boot),'rho_ci95':np.quantile(boot,[.025,.975]).tolist() if boot else None,'interpretation':'Exploratory external functional association of failed clinical signature; unadjusted, not clinical or spatial validation.'}

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('inventory'); q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('download'); q.add_argument('--ids',nargs='+',required=True); q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('evaluate'); q.add_argument('--signature',type=Path,required=True); q.add_argument('--expression',type=Path,required=True); q.add_argument('--review',type=Path,required=True); q.add_argument('--out',type=Path,required=True); q.add_argument('--confirm-high-auc-resistant',action='store_true'); q.add_argument('--provenance',required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='inventory':
        rows=inventory(client(),ROOTS); pd.DataFrame(rows).to_csv(a.out/'synapse_inventory.csv',index=False); log(f'[complete] entities={len(rows)}'); return
    if a.mode=='download':
        syn=client(); rows=[]
        for ident in a.ids:
            if not re.fullmatch(r'syn\d+',ident): raise ValueError('Use exact Synapse file IDs from reviewed inventory')
            target=a.out/ident; target.mkdir(exist_ok=True)
            obj=syn.get(ident,downloadLocation=str(target)); path=Path(obj.path)
            rows.append({'id':ident,'version':obj.get('versionNumber'),'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
            log(f'[download] {ident} bytes={path.stat().st_size} sha256={rows[-1]["sha256"]}')
        (a.out/'downloads.json').write_text(json.dumps(rows,indent=2)); return
    if not a.confirm_high_auc_resistant: raise ValueError('Review response definition: higher AUC must indicate greater resistance')
    if (a.out/'metrics.json').exists(): raise FileExistsError('Refusing to overwrite previous evaluation')
    if sha(a.signature)!=LOCK: raise ValueError('Signature hash does not match locked Phase 6B model')
    sig=json.loads(a.signature.read_text()); t=pd.read_csv(a.review,dtype={'sample_id':str,'patient_id':str}); y=validate_table(t)
    # Reject duplicate raw headers before pandas can mangle them.
    import csv,gzip
    op=gzip.open if str(a.expression).endswith('.gz') else open
    with op(a.expression,'rt',newline='') as f: header=next(csv.reader(f))
    if len(header)!=len(set(header)) or header[0]!='gene': raise ValueError('Expected unique CSV header: gene,sample1,...')
    e=pd.read_csv(a.expression,index_col='gene'); log(f'[input] expression={e.shape} reviewed_patients={len(t)} ranking_genes={len(sig["genes"])}')
    if not set(t.sample_id)<=set(e.columns): raise ValueError('Reviewed sample IDs not found in expression matrix')
    scores,zeros=frozen_scores(e.loc[:,t.sample_id.tolist()],sig); x=scores.to_numpy(); log(f'[score] n={len(x)} range=[{x.min():.5f},{x.max():.5f}] median_zero_genes={np.median(zeros)}')
    result=infer(x,y); result.update({'signature_sha256':LOCK,'expression_sha256':sha(a.expression),'review_sha256':sha(a.review),'provenance':a.provenance,'ranking_genes':len(sig['genes']),'endpoint':'continuous bortezomib ex vivo AUC, higher = resistant'})
    # No identifiers in export; row order matches reviewed manifest.
    pd.DataFrame({'row':np.arange(len(t)),'score':x,'response_auc':y,'zero_genes':zeros}).to_csv(a.out/'scores.csv',index=False)
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2)); log(json.dumps(result,indent=2))
if __name__=='__main__': main()
