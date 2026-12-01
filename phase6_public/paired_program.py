"""Reviewed, assay-constrained paired lineage contrasts. No fitting to spatial outcomes.
Input matrix: unique HGNC symbols in gene column, exact reviewed sample columns,
nonnegative linear expression (not log transformed). Sample sheet explicitly
records study, lineage, condition, sample, approved, source. One study per run.
No inferential p-values from technical replicates or small lineage sets.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

class PairedProgram:
    def __init__(self, universe):
        self.genes=list(universe)
        if len(set(self.genes))!=len(self.genes) or len(self.genes)<2:
            raise ValueError('Invalid frozen universe')
    def contrasts(self, matrix, review):
        required={'sample','study','lineage','condition','approved','source'}
        if not required.issubset(review.columns): raise ValueError('Missing review fields')
        if review.empty or review[list(required)].isna().any().any(): raise ValueError('Empty review or missing values')
        if review['sample'].duplicated().any() or matrix.index.duplicated().any() or matrix.columns.duplicated().any(): raise ValueError('Duplicate sample/gene')
        if not review['approved'].astype(str).str.lower().eq('true').all() or review['source'].astype(str).str.strip().eq('').any(): raise ValueError('Explicit review required')
        if review['study'].nunique()!=1 or not set(review.condition).issubset({'WT','BTZ_R'}): raise ValueError('One study; only WT and chronic BTZ_R')
        if set(review['sample'])-set(matrix.columns) or set(self.genes)-set(matrix.index): raise ValueError('Missing samples or frozen genes; no silent dropping')
        vals=matrix.loc[self.genes,review['sample']].to_numpy(dtype=float).T
        if not np.isfinite(vals).all() or (vals<0).any(): raise ValueError('Invalid linear expression')
        if (np.ptp(vals,axis=1)==0).any(): raise ValueError('Constant sample expression')
        ranks=pd.DataFrame(rankdata(vals,axis=1,method='average')/(len(self.genes)+1),index=review['sample'],columns=self.genes)
        rows={}
        for line,g in review.groupby('lineage'):
            if set(g.condition)!={'WT','BTZ_R'}: raise ValueError(f'Unpaired lineage {line}')
            wt=g.loc[g.condition.eq('WT'),'sample']; rr=g.loc[g.condition.eq('BTZ_R'),'sample']
            rows[line]=ranks.loc[rr].median()-ranks.loc[wt].median()
            print(f'[paired] {line} WT={len(wt)} BTZ_R={len(rr)} genes={len(self.genes)}',flush=True)
        if len(rows)<2: raise ValueError('At least two distinct reviewed lineages required')
        return pd.DataFrame(rows).T
    def discover(self, effects, margin=.05):
        # prespecified exploratory screen: same direction and >= margin in all lineages
        pos=(effects>=margin).all(axis=0); neg=(effects<=-margin).all(axis=0)
        weights={g:1 for g in effects.columns[pos]};weights.update({g:-1 for g in effects.columns[neg]})
        return {'universe':self.genes,'weights':weights,'margin':margin,'discovery_lineages':effects.index.tolist(), 'status':'candidate_only' if weights else 'no_candidate'}
    def validate(self,effects,program):
        if program['universe']!=self.genes: raise ValueError('Ranking universe mismatch')
        if set(effects.index)&set(program['discovery_lineages']): raise ValueError('Overlapping lineage names; review ancestry and aliases before use')
        w=pd.Series(program['weights'],dtype=float)
        if w.empty: raise ValueError('No candidate program; stop')
        signed=effects[w.index]*w
        return pd.DataFrame({'mean_signed_rank_gain':signed.mean(axis=1),'fraction_direction_agreement':(signed>0).mean(axis=1),'genes':len(w)})

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['discover','validate']);p.add_argument('--matrix',required=True);p.add_argument('--review',required=True);p.add_argument('--universe',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--program');a=p.parse_args()
    if a.out.exists(): raise SystemExit('Output directory already exists; preserve results')
    genes=json.loads(Path(a.universe).read_text()); model=PairedProgram(genes)
    # check original CSV headers before pandas can mangle duplicates
    import csv,gzip
    opener=gzip.open if str(a.matrix).endswith('.gz') else open
    with opener(a.matrix,'rt',newline='') as f:
        header=next(csv.reader(f));
    if len(header)!=len(set(header)) or not header or header[0]!='gene': raise ValueError('Unique headers; first column gene')
    m=pd.read_csv(a.matrix,index_col='gene');r=pd.read_csv(a.review,dtype=str)
    print(f'[input] matrix={m.shape} review={r.shape} ranking_genes={len(genes)}',flush=True)
    eff=model.contrasts(m,r); a.out.mkdir(parents=True);eff.to_csv(a.out/'lineage_effects.csv',index_label='lineage')
    audit={k:sha(getattr(a,k)) for k in ['matrix','review','universe']}
    if a.mode=='discover':
        program=model.discover(eff);program['discovery_study']=r.study.iloc[0];program['input_sha256']=audit
        (a.out/'program.json').write_text(json.dumps(program,indent=2)+'\n');print(f'[candidate] genes={len(program["weights"])}',flush=True)
    else:
        if not a.program: raise ValueError('--program required')
        program=json.loads(Path(a.program).read_text())
        if program['discovery_study']==r.study.iloc[0]: raise ValueError('Validation study overlaps discovery')
        audit['program']=sha(a.program); result=model.validate(eff,program);result.to_csv(a.out/'validation_lineages.csv',index_label='lineage'); print(result.to_string(),flush=True)
    (a.out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':main()
