"""Freeze explicitly reviewed, fully measured endpoints and their denominator."""
import argparse
import hashlib
import json
from pathlib import Path


def freeze(panel, candidates, names, output, universe=None, signature=None, reviewed_by=None):
    if not reviewed_by: raise ValueError('Record the human reviewer of the endpoint and assay definitions')
    report=json.loads(Path(panel).read_text()); raw=json.loads(Path(candidates).read_text())['programs']; common=set(report['intersection'])
    if not names or not set(names)<=raw.keys(): raise ValueError('Choose explicit known candidate program names')
    programs={name:dict(weights={g:1. for g in raw[name]},transform='abundance') if isinstance(raw[name],list) else raw[name] for name in names}
    if signature:
        candidate=json.loads(Path(signature).read_text()); evidence=candidate.get('evidence',{})
        if evidence.get('synthetic') is not False: raise ValueError('Synthetic or unclassified signature cannot be promoted to human registry')
        if not evidence.get('discovery_sha256') or not evidence.get('validation_sha256'): raise ValueError('Signature provenance missing')
        programs['reviewed_drug_response_candidate']={**candidate,'status':'reviewed_candidate_not_clinically_validated'}
    denominator=sorted(common) if universe is None else json.loads(Path(universe).read_text())
    if signature and set(evidence.get('universe',[]))!=set(denominator): raise ValueError('Signature discovery and spatial denominator must match; refit signature on shared universe')
    selected={g for p in programs.values() for g in p['weights']}
    if len(denominator)!=len(set(denominator)) or not selected<set(denominator) or not set(denominator)<=common: raise ValueError(f'Panel/denominator incompatible; missing genes={sorted(selected-common)}')
    spec=dict(synthetic_only=False,provenance='Human-reviewed investigator-defined candidates; no clinical validation implied',reviewed_by=reviewed_by,panel_sha256=hashlib.sha256(Path(panel).read_bytes()).hexdigest(),universe=denominator,programs=programs)
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(spec,indent=2)+'\n'); print(f'[freeze] shared_panel={len(common)}, denominator={len(denominator)}, selected_genes={len(selected)}, programs={len(programs)}; frozen, no silent gene dropping',flush=True)
    return spec


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--panel',required=True); p.add_argument('--candidates',default='resources/programs_v2.json'); p.add_argument('--programs',nargs='+',required=True); p.add_argument('--output',required=True); p.add_argument('--universe'); p.add_argument('--signature'); p.add_argument('--reviewed-by',required=True); a=p.parse_args(); freeze(a.panel,a.candidates,a.programs,a.output,a.universe,a.signature,a.reviewed_by)
