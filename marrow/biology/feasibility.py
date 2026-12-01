"""Inspect actual target coverage and transcript detection before image acquisition."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from marrow.common import log, write_json
from marrow.data.xenium import XeniumReader


class MolecularFeasibility:
    def run(self, manifest, candidates, out):
        path = Path(manifest); rows = json.loads(path.read_text())
        spec = json.loads(Path(candidates).read_text())['programs']
        genes = sorted({g for p in spec.values() for g in (p if isinstance(p,list) else p['weights'])})
        if not rows or len({r['slide'] for r in rows}) != len(rows): raise ValueError('Nonempty unique slides required')
        details, panels, programs = [], [], []
        for row in rows:
            counts, names, ids = XeniumReader.matrix(path.parent / row['matrix']); index = {g:i for i,g in enumerate(names)}; panels.append(set(index))
            total = np.asarray(counts.sum(1)).ravel()
            for g in genes:
                v=counts[:,index[g]].toarray().ravel() if g in index else None
                details.append(dict(slide=row['slide'],patient=row.get('patient'),gene=g,present=v is not None,detected_fraction=float((v>0).mean()) if v is not None else None,transcripts=int(v.sum()) if v is not None else None))
            for name,p in spec.items():
                members=list(p if isinstance(p,list) else p['weights']); present=[g for g in members if g in index]
                v=np.asarray(counts[:,[index[g] for g in present]].sum(1)).ravel()
                programs.append(dict(slide=row['slide'],program=name,genes_expected=len(members),genes_present=len(present),missing=';'.join(sorted(set(members)-set(present))),detected_fraction=float((v>0).mean()) if present else None))
            log(f'[feasibility] {row["slide"]}: cells={len(ids)}, genes={len(names)}, median_total={np.median(total):.1f}, zero_depth={(total==0).sum()}, candidate_genes={len(set(genes)&set(index))}/{len(genes)}')
        common=set.intersection(*panels); report=dict(slides=len(rows),intersection=sorted(common),candidate_genes=genes,missing=sorted(set(genes)-common),compatible_programs=[name for name,p in spec.items() if set(p if isinstance(p,list) else p['weights'])<=common])
        out=Path(out); out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(details).to_csv(out/'gene_detection.csv',index=False); pd.DataFrame(programs).to_csv(out/'program_detection.csv',index=False); write_json(out/'panel_report.json',report)
        log(f'[feasibility] shared genes={len(common)}, complete programs={len(report["compatible_programs"])}/{len(spec)}; no silent target modification')
        return report
