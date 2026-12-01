"""Join downloaded sample files to reviewed, explicit patient and registration metadata."""
import argparse
import json
from pathlib import Path


def assemble(acquired, reviewed, output):
    acquired=Path(acquired); reviewed=Path(reviewed)
    raw=json.loads(acquired.read_text()); mapping=json.loads(reviewed.read_text())
    if len({r['accession'] for r in raw})!=len(raw) or len({r['accession'] for r in mapping})!=len(mapping): raise ValueError('Duplicate accession')
    source={r['accession']:r for r in raw}; rows=[]
    for r in mapping:
        a=source[r['accession']]
        if not r.get('patient') or not r.get('registration_reviewed') or not r.get('coordinate_source'): raise ValueError('Patient, coordinate_source and reviewed registration required')
        projection_path=Path(r['projection']); projection_path=projection_path if projection_path.is_absolute() else reviewed.parent/projection_path
        meta=json.loads(projection_path.read_text()); image=Path(meta['image']); image=image if image.is_absolute() else (Path.cwd()/image).resolve()
        matrix=Path(a['matrix']); cells=Path(r.get('cells',a.get('cells','')))
        if not cells.is_absolute(): cells=(reviewed.parent/cells).resolve()
        if not matrix.is_file() or not cells.is_file() or not image.is_file(): raise FileNotFoundError(f'Missing files for {r["accession"]}')
        rows.append(dict(patient=r['patient'],slide=r['accession'],matrix=str(matrix.resolve()),cells=str(cells),image=str(image),pixel_um=meta['pixel_um'],origin_um=meta['origin_um'],registration_reviewed=True,coordinate_source=r['coordinate_source'],cohort=r.get('cohort'),**({'mask':r['mask']} if r.get('mask') else {})))
    if not rows: raise ValueError('Empty reviewed sample set')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(rows,indent=2)+'\n'); print(f'[manifest] {len(rows)} reviewed slides, {len({r["patient"] for r in rows})} patient IDs; coordinate provenance preserved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--acquired',required=True); p.add_argument('--reviewed',required=True); p.add_argument('--out',required=True); a=p.parse_args(); assemble(a.acquired,a.reviewed,a.out)
