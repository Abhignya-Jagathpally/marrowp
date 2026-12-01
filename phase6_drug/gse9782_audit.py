#!/usr/bin/env python3
"""Download GEO series matrices and audit sample metadata; no model fitting."""
import argparse, csv, gzip, hashlib, json, os, re, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE9nnn/GSE9782/matrix/'
PLATFORMS = ('GPL96', 'GPL97')

def log(s): print(s, flush=True)
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def fetch(p, local):
    if p.exists(): log(f'[cache] {p} bytes={p.stat().st_size}'); return
    if local: raise FileNotFoundError(p)
    tmp = p.with_suffix(p.suffix+'.part')
    try:
        with urllib.request.urlopen(BASE+p.name, timeout=90) as src, tmp.open('wb') as dst:
            total=0
            for block in iter(lambda:src.read(1024*1024), b''):
                dst.write(block); total+=len(block)
                if total//(16*1024*1024) != (total-len(block))//(16*1024*1024): log(f'[download] {p.name} bytes={total}')
            expected=src.headers.get('Content-Length')
            if expected and total!=int(expected): raise ValueError('incomplete download')
        os.replace(tmp,p)
    finally:
        if tmp.exists(): tmp.unlink()

def parse(p, platform):
    meta=[]; table=False; ended=False; probe_count=0; probes=set(); ids=None; sample_cols=None
    with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
        for raw in f:
            line=raw.rstrip('\r\n')
            if line=='!series_matrix_table_begin': table=True; continue
            if line=='!series_matrix_table_end': table=False; ended=True; continue
            if table:
                row=next(csv.reader([line], delimiter='\t'))
                if sample_cols is None:
                    if row[0]!='ID_REF': raise ValueError('unexpected expression header')
                    sample_cols=row[1:]; continue
                if len(row)!=len(sample_cols)+1: raise ValueError('ragged expression row')
                if row[0] in probes: raise ValueError('duplicate probe')
                probes.add(row[0]); probe_count+=1
                continue
            if line.startswith('!Sample_'):
                row=next(csv.reader([line], delimiter='\t')); meta.append((row[0],row[1:]))
    fields=dict((k,v) for k,v in meta if k!='!Sample_characteristics_ch1')
    ids=fields['!Sample_geo_accession']; titles=fields['!Sample_title']
    if not ended or sample_cols!=ids or len(ids)!=len(set(ids)) or not probe_count or len(titles)!=len(ids): raise ValueError('invalid matrix layout or incomplete file')
    records=[{'platform':platform,'gsm':g,'sample_title':t} for g,t in zip(ids,titles)]
    for k,vals in meta:
        if k!='!Sample_characteristics_ch1': continue
        if len(vals)!=len(ids): raise ValueError('ragged characteristics')
        for r,v in zip(records,vals):
            m=re.match(r'^\s*([^:=]+?)\s*[:=]\s*(.*)$',v)
            if not m: continue
            key=re.sub(r'[^a-z0-9]+','_',m[1].lower()).strip('_')
            if key in r and r[key]!=m[2]: raise ValueError(f'conflicting field {key}')
            r[key]=m[2]
    for r in records:
        for key in ('treatment','studycode','pgx_response','pgx_responder'):
            r.setdefault(key,'')
    log(f'[parse] {platform} samples={len(ids)} probes={probe_count} sha256={sha(p)}')
    return records, {'platform':platform,'file':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'samples':len(ids),'probes':probe_count}

def write_csv(path, records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(records)

def audit(records):
    groups=defaultdict(list)
    for r in records:
        if not r['sample_title'].strip(): raise ValueError('empty sample title')
        groups[r['sample_title']].append(r)
    titles=[]
    for title,rs in sorted(groups.items()):
        result={'sample_title':title,'n_arrays':len(rs),'platforms':';'.join(sorted({r['platform'] for r in rs}))}
        problems=[]
        if len(rs)!=len({r['platform'] for r in rs}): problems.append('repeated_platform')
        for key in ('treatment','studycode','pgx_response','pgx_responder'):
            values={r[key].strip() for r in rs}
            if len(values)!=1: problems.append('conflicting_'+key)
            result[key]=';'.join(sorted(values))
        if any(not result[k] for k in ('treatment','studycode','pgx_response','pgx_responder')): problems.append('missing_required_metadata')
        result['review_flags']=';'.join(problems)
        titles.append(result)
    counts=Counter((r['studycode'],r['treatment'],r['pgx_response'],r['pgx_responder']) for r in titles if not r['review_flags'])
    count_rows=[dict(zip(('studycode','treatment','pgx_response','pgx_responder','unique_sample_titles'),(*k,v))) for k,v in sorted(counts.items())]
    return titles,count_rows

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--raw',type=Path,default=Path('datasets/drug/GSE9782')); ap.add_argument('--out',type=Path,default=Path('runs/drug_gse9782_audit')); ap.add_argument('--local-only',action='store_true'); args=ap.parse_args()
    args.raw.mkdir(parents=True,exist_ok=True); args.out.mkdir(parents=True,exist_ok=True)
    records=[]; files=[]
    for platform in PLATFORMS:
        p=args.raw/f'GSE9782-{platform}_series_matrix.txt.gz'; fetch(p,args.local_only); r,m=parse(p,platform); records.extend(r); files.append(m)
    titles,counts=audit(records)
    # Deliberately restrict export to non-demographic fields needed for design.
    keep=('platform','gsm','sample_title','treatment','studycode','pgx_response','pgx_responder')
    write_csv(args.out/'array_metadata.csv',[{k:r[k] for k in keep} for r in records]); write_csv(args.out/'sample_linkage_review.csv',titles); write_csv(args.out/'response_counts.csv',counts)
    report={'accession':'GSE9782','files':files,'array_records':len(records),'unique_sample_titles':len(titles),'flagged_titles':sum(bool(r['review_flags']) for r in titles),'patient_identity_verified':False,'model_fitted':False,'warning':'Titles are candidate linkage keys, not independently verified patients. Review treatment, response and trial definitions before fitting.'}
    (args.out/'audit.json').write_text(json.dumps(report,indent=2)+'\n'); log(json.dumps(report,indent=2))
if __name__=='__main__': main()
