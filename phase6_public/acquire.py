"""Public GEO acquisition; no authentication, no model fitting, no label inference."""
import argparse, csv, gzip, hashlib, json, re, shutil, urllib.request
from pathlib import Path

SERIES = {
    'GSE160572': ['suppl/GSE160572_MM_surfaceome.csv.gz'],
    'GSE136725': ['suppl/GSE136725_Multiple_myeloma.fpkm.txt.gz'],
    'GSE52369': ['matrix/GSE52369_series_matrix.txt.gz'],
    'GSE189460': [],
    'GSE159426': [],  # expression already acquired in Phase 6C
    'GSE148715': ['suppl/GSE148715_TPM_all_samples.txt.gz'],
}
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo'

def root(accession):
    return f'{BASE}/series/{accession[:-3]}nnn/{accession}'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def validate(path):
    with gzip.open(path,'rb') as f:
        for _ in iter(lambda:f.read(1024*1024),b''): pass

def acquire(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        try: validate(path)
        except (OSError, EOFError): raise ValueError(f'Invalid cached gzip: {path}; move aside before retry')
        print(f'[cached] {path}',flush=True)
    else:
        part=path.with_name(path.name+'.part')
        try:
            with urllib.request.urlopen(url,timeout=90) as src, part.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            validate(part)
            part.replace(path)
        finally:
            if part.exists(): part.unlink()
    result={'url':url,'path':str(path),'bytes':path.stat().st_size,'sha256':digest(path)}
    print(f'[verified gzip] {path.name} bytes={result["bytes"]} sha256={result["sha256"]}',flush=True)
    return result

def sample_metadata(path):
    records=[]; current=None
    with gzip.open(path,'rt',encoding='utf-8',errors='replace') as f:
        for line in f:
            if line.startswith('^'):
                if current is not None: records.append(current)
                current={'gsm':line.split('=',1)[1].strip(),'fields':{}} if line.startswith('^SAMPLE = ') else None
            elif current is not None and line.startswith('!Sample_') and ' = ' in line:
                k,v=line.rstrip('\n').split(' = ',1)
                current['fields'].setdefault(k,[]).append(v)
        if current is not None: records.append(current)
    if not records or len({r['gsm'] for r in records})!=len(records): raise ValueError('missing/duplicate sample metadata')
    return records

def preview(path):
    lines=[]; in_matrix=False
    with gzip.open(path,'rt',encoding='utf-8-sig',errors='replace') as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'): in_matrix=True; continue
            if line.startswith('!') or line.startswith('^'): continue
            if line.strip(): lines.append(line.rstrip('\n'))
            if len(lines)==3: break
    return lines

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True); p.add_argument('--series',nargs='+',choices=list(SERIES),default=['GSE160572','GSE52369','GSE136725']); args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); inventory=[]; failures=[]
    for accession in args.series:
        files=SERIES[accession]
        try:
            folder=args.raw/accession; soft=f'soft/{accession}_family.soft.gz'
            print(f'[start] {accession}',flush=True)
            for rel in [soft,*files]:
                path=folder/Path(rel).name
                inventory.append(acquire(root(accession)+'/'+rel,path))
                if rel==soft:
                    recs=sample_metadata(path)
                    (args.out/f'{accession}_metadata.json').write_text(json.dumps(recs,indent=2)+'\n')
                    with (args.out/f'{accession}_samples.csv').open('w',newline='') as f:
                        w=csv.writer(f);w.writerow(['gsm','title','organism','source','characteristics','treatment','description'])
                        for r in recs:
                            d=r['fields'];w.writerow([r['gsm'],*[' | '.join(d.get('!Sample_'+k,[])) for k in ['title','organism_ch1','source_name_ch1','characteristics_ch1','treatment_protocol_ch1','description']]])
                    print(f'[metadata] {accession} samples={len(recs)}',flush=True)
                else:
                    lines=preview(path)
                    if not lines: raise ValueError('no expression preview')
                    (args.out/f'{accession}_expression_preview.txt').write_text('\n'.join(lines)+'\n')
                    print(f'[expression header] {accession} {lines[0][:500]}',flush=True)
        except Exception as e:
            failures.append({'series':accession,'error':str(e)})
            print(f'[blocked] {accession}: {e}',flush=True)
    (args.out/'inventory.json').write_text(json.dumps({'files':inventory,'failures':failures},indent=2)+'\n')
    if failures: raise SystemExit(1)
if __name__=='__main__': main()
