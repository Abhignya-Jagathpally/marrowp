"""Consolidated entry point. Historical --mode commands delegate to legacy CLI."""
import argparse
import sys
from pathlib import Path

def main():
    if len(sys.argv)>1 and sys.argv[1].startswith('--') and sys.argv[1] not in ('--help','-h'):
        from legacy_main import main as old
        old(); return
    if len(sys.argv)>1 and sys.argv[1]=='program-screen':
        from marrow.biology.screen.main import main as screen
        sys.argv.pop(1); screen(); return
    if len(sys.argv)>1 and sys.argv[1]=='human-research':
        from marrow.multiscale.entry import main as human
        human(sys.argv[2:]); return
    if len(sys.argv)>1 and sys.argv[1]=='geometric':
        from marrow.geometric.entry import main as geometric
        geometric(sys.argv[2:]); return
    p=argparse.ArgumentParser(description='MarrowP: multiscale research and frozen evidence')
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('research-smoke',help='Run multiscale CLIP and MeanFlow synthetic integration')
    q.add_argument('--config',default='configs/multiscale_smoke.yaml'); q.add_argument('--out',required=True)
    sub.add_parser('final-report',help='Rebuild the frozen Phase 10 atlas and figures without model fitting')
    sub.add_parser('verify-evidence',help='Verify frozen regional support and original prediction artifacts')
    q=sub.add_parser('matched-reliability',help='Reproduce pooled targets and calculate technical split-half repeatability')
    q.add_argument('--config',default='configs/phase10.yaml'); q.add_argument('--manifest'); q.add_argument('--out')
    a=p.parse_args()
    if a.cmd=='research-smoke':
        from marrow.multiscale.study import run
        run(a.config,a.out); return
    if a.cmd=='final-report':
        from reports.final.build import main as build_report
        build_report(); return
    from marrow.reliability.matched import FrozenSupport,SplitAudit,sha,ROOT
    if a.cmd=='verify-evidence':
        import json
        f=FrozenSupport(); d=ROOT/'evidence/phase9d/diagnostic_source'; j=json.loads((d/'verification.json').read_text())
        for x in j['chunks']+j['files']:
            path=d/x['file']
            if sha(path)!=x['sha256'] or path.stat().st_size!=x['bytes']: raise ValueError('Diagnostic source mismatch: '+str(path))
        print(f'[evidence] verified {len(j["chunks"])+len(j["files"])} original artifacts, {len(f.lock)} frozen hashes',flush=True)
    else:
        import yaml
        cfg=yaml.safe_load(Path(a.config).read_text()); SplitAudit(cfg['repeats'],cfg['seed'],cfg['min_regions']).run(a.manifest or cfg['manifest'],a.out or cfg['output'])
if __name__=='__main__': main()
