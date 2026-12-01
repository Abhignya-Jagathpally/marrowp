"""Verify the intact local TPM matrix and export only the frozen ranking rows."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from screen import sha, LOCK
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'phase7_public'))
from bridge import FrozenScorer, read_matrix, load_program

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--score-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    audit=json.loads((a.score_dir/'audit.json').read_text()); saved=a.score_dir/'scores.csv'
    if audit['study']!='GSE148715' or audit['program_sha256']!=LOCK or audit['matrix_sha256']!=sha(a.matrix) or audit['scores_sha256']!=sha(saved): raise ValueError('Original matrix/score/program hash mismatch')
    if a.out.exists(): raise ValueError('Output exists')
    u,w=load_program(); m=read_matrix(a.matrix,'GSE148715'); scores,det=FrozenScorer(u,w).score(m)
    original=pd.read_csv(saved,dtype={'sample_id':str}); merged=original.merge(scores,on='sample_id',validate='one_to_one',suffixes=('_old','_new'))
    if len(merged)!=len(original) or len(merged)!=len(scores): raise ValueError('Sample coverage mismatch')
    diff=float(np.max(np.abs(merged.score_old-merged.score_new)))
    if diff>1e-12 or any((merged[f'{k}_old']!=merged[f'{k}_new']).any() for k in ['ranking_genes_detected','program_genes_detected']): raise ValueError('Score or detection mismatch')
    a.out.mkdir(parents=True); path=a.out/'ranking292.csv.gz';m.loc[u].to_csv(path,index_label='gene',compression='gzip')
    report=dict(program_sha256=LOCK,matrix_sha256=audit['matrix_sha256'],original_scores_sha256=audit['scores_sha256'],compact_matrix_sha256=sha(path),samples=len(merged),genes=len(u),maximum_score_discrepancy=diff)
    (a.out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
