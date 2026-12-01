"""Exact slide/barcode join for investigator-reviewed labels; no inferred labels."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
import yaml


def attach(manifest, labels, config, out, reviewer, source, min_coverage, partial_diagnostic=False):
    if not reviewer.strip() or not source.strip() or not (0<=min_coverage<=1 if partial_diagnostic else 0<min_coverage<=1): raise ValueError('Explicit provenance and coverage threshold required')
    if partial_diagnostic and min_coverage!=0: raise ValueError('Partial diagnostic retains all specimens; use explicit zero threshold')
    manifest=Path(manifest).resolve(); out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=True)
    rows=json.loads(manifest.read_text()); tab=pd.read_csv(labels,dtype=str)
    keys=['slide','cell_id']; cols=keys+['cell_type']
    if not set(cols)<=set(tab.columns) or tab[cols].isna().any().any() or tab.duplicated(keys).any(): raise ValueError('Expected nonempty unique slide,cell_id,cell_type labels')
    if (tab[cols].apply(lambda x:x.str.strip().eq(''))).any().any(): raise ValueError('Empty annotation')
    if not set(tab.slide)<=set(r['slide'] for r in rows): raise ValueError('Unmapped annotation slide')
    report=[]; vocab=set()
    for r in rows:
        for k in ('matrix','image','cells','mask'):
            if r.get(k): r[k]=str((manifest.parent/r[k]).resolve())
        p=Path(r['cells']); cells=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p,dtype={'cell_id':str})
        if cells.cell_id.isna().any() or cells.cell_id.duplicated().any(): raise ValueError('Invalid coordinate cell identifiers')
        cells['cell_id']=cells.cell_id.astype(str); lab=tab.loc[tab.slide==r['slide'],['cell_id','cell_type']]
        if not set(lab.cell_id)<=set(cells.cell_id): raise ValueError(f"{r['slide']}: label barcode absent from coordinates")
        joined=cells.drop(columns=['cell_type'],errors='ignore').merge(lab,on='cell_id',how='left',validate='one_to_one',sort=False)
        n=joined.cell_type.notna().sum(); coverage=n/len(cells)
        print(f"[composition] {r['slide']}: coordinates={len(cells)}, labels={n}, coverage={coverage:.4f}; unknown={len(cells)-n}",flush=True)
        if n==0: raise ValueError(f'{r["slide"]}: no author labels at all')
        if coverage<min_coverage: raise ValueError(f"{r['slide']}: coverage below prespecified threshold")
        joined.cell_type=joined.cell_type.fillna('unknown'); vocab.update(joined.cell_type)
        dest=out/f"{r['slide']}_cells.csv.gz"; joined.to_csv(dest,index=False); r['cells']=str(dest)
        report.append(dict(slide=r['slide'],n_cells=len(cells),matched=int(n),coverage=coverage))
    cfg=yaml.safe_load(Path(config).read_text()); cfg['regional']['cell_types']=sorted(vocab); cfg['regional']['require_composition']=True
    cfg['regional']['variants']+=['boosted_composition','boosted_composition_local','boosted_composition_local_nuclear']
    if partial_diagnostic:
        cfg['regional']['variants']+=['boosted_composition_availability','boosted_composition_availability_local','boosted_composition_availability_local_nuclear']
    cfg['regional']['variants']=list(dict.fromkeys(cfg['regional']['variants']))
    (out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n'); (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False)); pd.DataFrame(report).to_csv(out/'coverage.csv',index=False)
    (out/'provenance.json').write_text(json.dumps(dict(reviewer=reviewer,source=source,min_coverage=min_coverage,partial_diagnostic=partial_diagnostic,estimand='all image-eligible regions; partial RNA-QC-selected labels and unknown category; exploratory only',label_sha256=hashlib.sha256(Path(labels).read_bytes()).hexdigest(),label_semantics='RNA-derived privileged diagnostic; not deployment input; target leakage requires independent review'),indent=2)+'\n')
    print(f'[composition] {len(rows)} slides -> {len(vocab)} labels; no cells removed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True);p.add_argument('--labels',required=True);p.add_argument('--config',default='configs/human_nuclear.yaml');p.add_argument('--out',required=True);p.add_argument('--reviewer',required=True);p.add_argument('--source',required=True);p.add_argument('--min-coverage',type=float,required=True);p.add_argument('--partial-diagnostic',action='store_true');a=p.parse_args();attach(a.manifest,a.labels,a.config,a.out,a.reviewer,a.source,a.min_coverage,a.partial_diagnostic)
