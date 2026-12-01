import argparse
import json
from pathlib import Path

import torch
from marrow.common import config,write_json,log
from marrow.multiscale.cohort import PairedManifest,CohortBuilder
from marrow.multiscale.human import Cache,HumanStudy

class ManifestJoin:
    @staticmethod
    def run(molecular,images,out):
        m=Path(molecular).resolve();i=Path(images).resolve(); rows=json.loads(m.read_text()); img=json.loads(i.read_text()); lookup={r['slide']:r for r in img}
        if len(lookup)!=len(img):raise ValueError('Duplicate image mapping')
        result=[];missing=[]
        for r in rows:
            sid=r['slide'];a=lookup.get(sid)
            if not a:missing.append(sid);continue
            if r.get('patient') and a.get('patient') and r['patient']!=a['patient']:raise ValueError(f'{sid}: inconsistent patient identity')
            z=dict(r);z.update({k:a[k] for k in ('image','pixel_um','origin_um','patient','identity_source','registration_reviewed','registration_source') if k in a and a[k] is not None})
            for k in ('matrix','cells'):z[k]=str((m.parent/r[k]).resolve())
            z['image']=str((i.parent/a['image']).resolve());result.append(z)
        write_json(out,result);log(f'[join] paired={len(result)}/{len(rows)} missing_images={missing}; identity/registration not manufactured')


def main(argv=None):
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('images');q.add_argument('--molecular',required=True);q.add_argument('--existing');q.add_argument('--root',required=True);q.add_argument('--raw-root',action='append',default=[]);q.add_argument('--download',action='store_true');q.add_argument('--slides',nargs='+')
    q=sub.add_parser('join');q.add_argument('--molecular',required=True);q.add_argument('--images',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('cache');q.add_argument('--manifest',required=True);q.add_argument('--screen-audit');q.add_argument('--allow-provisional',action='store_true');q.add_argument('--allow-subset',action='store_true');q.add_argument('--config',default='configs/multiscale_human.yaml');q.add_argument('--device',default='cpu');q.add_argument('--out',required=True)
    q=sub.add_parser('study');q.add_argument('--cache',required=True);q.add_argument('--config',default='configs/multiscale_human.yaml');q.add_argument('--device',default='cpu');q.add_argument('--out',required=True)
    q=sub.add_parser('verify');q.add_argument('--run',required=True);q.add_argument('--out',required=True);q.add_argument('--maps-model')
    a=p.parse_args(argv)
    if a.command=='verify':
        from marrow.multiscale.exports import PredictionAudit
        PredictionAudit(a.run).run_audit(a.out,a.maps_model);return
    if a.command=='images':
        from marrow.multiscale.images import ImageProvisioner
        ImageProvisioner().run(a.molecular,a.existing,a.root,a.raw_root,a.download,a.slides);return
    if a.command=='join':ManifestJoin.run(a.molecular,a.images,a.out);return
    cfg=config(a.config);torch.set_num_threads(cfg['threads']);device=torch.device(a.device)
    if a.command=='cache':CohortBuilder(cfg,device).run(PairedManifest(a.manifest,a.allow_provisional,a.allow_subset),a.out,a.screen_audit)
    else:HumanStudy(cfg,device).run(Cache(a.cache),a.out)
