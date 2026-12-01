import argparse
from marrow.common import config
from marrow.multiscale.human import Cache
from marrow.geometric.study import GeometricStudy
from marrow.geometric.specificity import DominantGeneAudit
from marrow.geometric.verify import FieldAudit


def main(argv=None):
    p=argparse.ArgumentParser(description='MarrowP geometric residual field study');sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('study');q.add_argument('--cache',required=True);q.add_argument('--prior-audit',required=True);q.add_argument('--config',default='configs/geometric.yaml');q.add_argument('--device',default='cpu');q.add_argument('--out',required=True);q.add_argument('--raw-manifest');q.add_argument('--exclude',nargs='+',choices=['FRZB','IRF4'])
    q=sub.add_parser('specificity');q.add_argument('--cache',required=True);q.add_argument('--raw-manifest',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('cohere');q.add_argument('--cache',required=True);q.add_argument('--raw-manifest',required=True);q.add_argument('--run',required=True);q.add_argument('--out',required=True);q.add_argument('--models',nargs='+',default=['control:field','combined:field','combined:iid']);q.add_argument('--iterations',type=int,default=40);q.add_argument('--ridge',type=float,default=.05);q.add_argument('--batch',type=int,default=4)
    q=sub.add_parser('verify');q.add_argument('--run',required=True);q.add_argument('--out',required=True)
    a=p.parse_args(argv)
    if a.command=='verify':FieldAudit().run(a.run,a.out);return
    cache=Cache(a.cache)
    if a.command=='cohere':
        from marrow.geometric.coherence import CoherentStudy
        CoherentStudy().run(cache,a.raw_manifest,a.run,a.out,a.models,a.iterations,a.ridge,a.batch);return
    if a.command=='specificity':DominantGeneAudit().run(cache,a.raw_manifest,a.out);return
    if a.exclude:
        if not a.raw_manifest:p.error('--exclude requires --raw-manifest')
        DominantGeneAudit().run(cache,a.raw_manifest,a.out+'_specificity',a.exclude)
    GeometricStudy(config(a.config),a.device).run(cache,a.out,a.prior_audit)
