"""Create a proposed frozen registry from explicit reviewed genes; never silently drop missing genes."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--panel-report',required=True)
    p.add_argument('--universe',required=True,help='JSON array of curated denominator genes')
    p.add_argument('--programs',required=True,help='JSON object of reviewed program specifications')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    panel=set(json.loads(Path(a.panel_report).read_text())['intersection'])
    universe=json.loads(Path(a.universe).read_text())
    programs=json.loads(Path(a.programs).read_text())
    target={g for spec in programs.values() for g in spec['weights']}
    if len(set(universe))!=len(universe) or not set(universe)<=panel or not target<set(universe):
        raise ValueError(f'Incompatible registry; missing panel genes={sorted(set(universe)-panel)}, target genes outside universe={sorted(target-set(universe))}')
    spec=dict(synthetic_only=False,provenance='User-curated proposed registry; inspect biological and assay compatibility before training',universe=universe,programs=programs)
    Path(a.output).write_text(json.dumps(spec,indent=2)+'\n')
    print(f'[registry] panel intersection={len(panel)}, frozen universe={len(universe)}, target genes={len(target)}, programs={len(programs)}',flush=True)


if __name__=='__main__':
    main()
