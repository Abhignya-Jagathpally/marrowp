"""Reuse or provision projected DAPI; registration remains a technical review."""
import json
from pathlib import Path
import shutil
import urllib.request

from marrow.common import log, write_json
from marrow.biology.screen.main import sha
from scripts.project_dapi import project
from scripts.human_phase3 import registration

class ImageProvisioner:
    def run(self,molecular,existing,root,raw_roots,download=False,slides=None):
        molecular=Path(molecular).resolve();root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
        source=json.loads((Path(__file__).parents[1]/'biology/screen/image_sources.json').read_text()); urls={r['slide']:r['image'] for r in source['samples']}
        rows=json.loads(molecular.read_text()); lookup={}; result=[]; missing=[]
        if existing:
            existing=Path(existing).resolve();old=json.loads(existing.read_text());lookup={r['slide']:r for r in old}
            if len(lookup)!=len(old):raise ValueError('Duplicate existing image records')
        selected=set(slides) if slides else {r['slide'] for r in rows}
        if not selected<={r['slide'] for r in rows}:raise ValueError('Unknown requested slide')
        for r in rows:
            sid=r['slide']
            if sid not in selected:continue
            old=lookup.get(sid)
            if old and old.get('image') and (existing.parent/old['image']).is_file():
                new={k:old[k] for k in ('slide','pixel_um','origin_um','patient','identity_source','registration_reviewed','registration_source') if k in old};new['image']=str((existing.parent/old['image']).resolve());result.append(new);log(f'[reuse] {sid} {new["image"]}');continue
            dest=root/sid;dest.mkdir(exist_ok=True); url=urls[sid];name=url.rsplit('/',1)[-1];projection=dest/'dapi.npy';meta_path=projection.with_suffix('.projection.json')
            if projection.is_file() and meta_path.is_file():
                meta=json.loads(meta_path.read_text());log(f'[reuse projection] {sid}')
            else:
                candidate=[]
                for base in map(Path,raw_roots):
                    for n in (name,name.removesuffix('.gz')):
                        candidate.extend(sorted(base.rglob(n)))
                candidate.extend(p for p in (dest/name,dest/name.removesuffix('.gz')) if p.is_file())
                if candidate:raw=candidate[0]
                elif download:
                    raw=dest/name;part=dest/(name+'.part')
                    log(f'[download] {sid} {url}; free_bytes={shutil.disk_usage(dest).free}')
                    with urllib.request.urlopen(url,timeout=120) as response,part.open('wb') as f:shutil.copyfileobj(response,f,1024*1024)
                    part.replace(raw)
                else:missing.append(sid);continue
                log(f'[project] {sid} source={raw} bytes={raw.stat().st_size}')
                meta=project(raw,projection,level=1)
            cell=(molecular.parent/r['cells']).resolve()
            qc=registration(cell,projection,meta['pixel_um'],meta['origin_um'],dest)
            result.append(dict(slide=sid,image=str(projection),pixel_um=meta['pixel_um'],origin_um=meta['origin_um'],registration_reviewed=False,registration_source=None,patient=r.get('patient'),projection_sha256=sha(projection),registration_qc=qc['inside_fraction']))
        write_json(root/'image_manifest.json',result);log(f'[images] ready={len(result)}/{len(selected)} missing={missing}; no approval inferred')
