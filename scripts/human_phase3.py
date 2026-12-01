"""Human-only Phase 3: assay metadata, image pilot, reviewed manifest. No external counts read."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlparse, unquote

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from marrow.data.geo import GeoCatalog
from scripts.project_dapi import project

DEV = tuple(f'GSM{i}' for i in range(9035029, 9035039))
EXT = ('GSM10001168', 'GSM10001169', 'GSM10001172')
PILOT = ('GSM9035029', 'GSM9035032')
CANDIDATES = ('screen_cxcl12', 'screen_xbp1', 'screen_mzb1', 'screen_vcam1', 'screen_irf4', 'wnt5a_ror2_transcripts', 'screen_psmb5')


def log(s):
    print(s, flush=True)


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def file_identity(p):
    p = Path(p).resolve(); st = p.stat()
    return dict(path=str(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def select(rows, ids, key='accession'):
    lookup = {r[key]: r for r in rows}
    if len(lookup) != len(rows) or len(set(ids)) != len(ids) or not set(ids) <= set(lookup):
        raise ValueError(f'Duplicate or missing accession: {set(ids)-set(lookup)}')
    return [lookup[i] for i in ids]


def get_file(row, suffixes):
    urls = [u for u in row['files'] if unquote(urlparse(u).path).endswith(suffixes)]
    if len(urls) != 1:
        raise ValueError(f'{row["accession"]}: expected exactly one {suffixes}, got {len(urls)}')
    return urls[0]


def acquire_external(catalog, out):
    out = Path(out)
    spec = read_json(catalog)
    if spec['series'] != 'GSE345302': raise ValueError('Wrong external series')
    rows = []
    for r in select(spec['samples'], EXT):
        url = get_file(r, ('cell_feature_matrix.h5',))
        path = GeoCatalog.download(url, out/r['accession']/Path(unquote(urlparse(url).path)).name)
        rows.append(dict(accession=r['accession'], matrix=str(path.resolve()), patient=None, title=r['title']))
    write_json(out/'acquired.json', rows)
    log(f'[external-acquire] {len(rows)} matrices; no coordinates or images; no expression values evaluated')


def feature_names(path):
    """Read only the assay feature metadata (not data, indices, barcodes or counts)."""
    with h5py.File(path, 'r') as f:
        g = f['matrix/features']; names = g['name'].asstr()[:]
        if 'feature_type' in g: names = names[g['feature_type'].asstr()[:] == 'Gene Expression']
    if not len(names) or len(set(names)) != len(names): raise ValueError(f'{path}: empty/duplicate gene symbols')
    return set(names)


def panel(dev, ext, candidates, out, dev_ids=DEV, ext_ids=EXT):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    panels = {}; provenance = []
    for cohort, path, ids in [('development', dev, dev_ids), ('external', ext, ext_ids)]:
        for r in select(read_json(path), ids):
            names = feature_names(r['matrix']); panels[r['accession']] = names
            provenance.append(dict(cohort=cohort, accession=r['accession'], features=len(names), feature_sha256=hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()))
            log(f'[panel] {cohort} {r["accession"]}: gene-expression features={len(names)}; counts NOT read')
    d = set.intersection(*(panels[i] for i in dev_ids)); e = set.intersection(*(panels[i] for i in ext_ids)); common = d & e
    programs = read_json(candidates)['programs']; rows = []
    for name in CANDIDATES:
        genes = set(programs[name]); rows.append(dict(program=name, genes=';'.join(sorted(genes)), development_complete=genes<=d, external_complete=genes<=e, shared_complete=genes<=common, missing_shared=';'.join(sorted(genes-common))))
    pd.DataFrame(rows).to_csv(out/'candidate_compatibility.csv', index=False)
    write_json(out/'panel_report.json', dict(intersection=sorted(common), development_intersection=sorted(d), external_intersection=sorted(e), samples=provenance, external_counts_inspected=False, endpoint_selection='manual; developmental candidates only; no therapeutic validation'))
    log(f'[panel] development={len(d)}, external={len(e)}, shared={len(common)}, candidate complete={sum(r["shared_complete"] for r in rows)}/{len(rows)}')
    return rows


def registration(cells, image, pixel_um, origin_um, out):
    """Global and local visual QC; a brightness diagnostic is NOT an alignment test."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells_path = cells
    cells = pd.read_csv(cells, usecols=['x_centroid','y_centroid'])
    xy = (cells.to_numpy(float)-np.asarray(origin_um))/pixel_um
    im = np.load(image, mmap_mode='r', allow_pickle=False)
    if im.ndim != 2 or not np.isfinite(pixel_um) or pixel_um <= 0: raise ValueError('Invalid image/scale')
    finite = np.isfinite(xy).all(1)
    good = finite & (xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<im.shape[1])&(xy[:,1]<im.shape[0])
    if not good.any(): raise ValueError('No in-bounds cells')
    pts = xy[good]; stride = max(1, int(np.ceil(max(im.shape)/1500)))
    preview = im[::stride,::stride]; lo, hi = np.quantile(preview,[.01,.995])
    if not np.isfinite([lo,hi]).all() or hi<=lo: raise ValueError('Degenerate preview')
    fig, ax = plt.subplots(figsize=(10,8)); ax.imshow(preview,cmap='gray',vmin=lo,vmax=hi); ax.scatter(pts[:,0]/stride,pts[:,1]/stride,s=.4,c='orange',alpha=.25); ax.set_title('Overview: inspect orientation and scale'); fig.tight_layout(); fig.savefig(out/'overview.png',dpi=130); plt.close(fig)
    # Deterministic tissue-spanning crops: nearest observed cell to quantile-grid anchors.
    anchors = np.array([(x,y) for x in np.quantile(pts[:,0],[.2,.5,.8]) for y in np.quantile(pts[:,1],[.2,.5,.8])]); radius = max(8,int(round(50/pixel_um)))
    fig, axes = plt.subplots(3,3,figsize=(12,12))
    for ax,a in zip(axes.flat,anchors):
        x,y = pts[np.argmin(((pts-a)**2).sum(1))].astype(int)
        x0,x1=max(0,x-radius),min(im.shape[1],x+radius); y0,y1=max(0,y-radius),min(im.shape[0],y+radius)
        sel=pts[(pts[:,0]>=x0)&(pts[:,0]<x1)&(pts[:,1]>=y0)&(pts[:,1]<y1)]
        tile=im[y0:y1,x0:x1]; q=np.quantile(tile,[.01,.995]); ax.imshow(tile,cmap='gray',vmin=q[0],vmax=max(q[1],q[0]+1)); ax.scatter(sel[:,0]-x0,sel[:,1]-y0,s=9,facecolors='none',edgecolors='orange',linewidths=.6); ax.set_title(f'{len(sel)} centers'); ax.set_axis_off()
    fig.tight_layout(); fig.savefig(out/'local_overlays.png',dpi=150); plt.close(fig)
    report=dict(image_identity=file_identity(image), cells_identity=file_identity(cells_path), cells=len(xy),inside=int(good.sum()),inside_fraction=float(good.mean()),image_shape=list(im.shape),pixel_um=float(pixel_um),origin_um=list(origin_um),registration_reviewed=False,warning='In-bounds fraction does not establish registration. Inspect global and local overlays; cell centroids can differ from nuclear centroids.')
    write_json(out/'registration.json',report); log(f'[registration] {report}'); return report


def pilot(catalog, acquired, out, ids, level, channel, pixel_um=None, origin_um=(0.,0.)):
    out=Path(out).resolve(); rows=select(read_json(acquired),ids); spec=read_json(catalog)
    if spec['series']!='GSE299193': raise ValueError('Wrong development series')
    catalog_rows=select(spec['samples'],ids); review=[]
    for r,c in zip(rows,catalog_rows):
        sid=r['accession']; dest=out/sid; dest.mkdir(parents=True,exist_ok=True)
        url=get_file(c,('morphology.ome.tif.gz','morphology.ome.tif'))
        raw=GeoCatalog.download(url,dest/Path(unquote(urlparse(url).path)).name)
        image=dest/'dapi.npy'; meta=project(raw,image,level=level,channel=channel,pixel_um=pixel_um,origin_um=origin_um)
        registration(r['cells'],image,meta['pixel_um'],meta['origin_um'],dest)
        review.append(dict(accession=sid,patient='',patient_identity_source='',reviewer='',registration_reviewed=False,coordinate_source='Xenium assay cell centroids',projection=str(image.with_suffix('.projection.json')),registration_report=str(dest/'registration.json'),review_notes=''))
    write_json(out/'review_template.json',review); log(f'[pilot] {len(review)} image projections; approval NOT inferred')


def reviewed_manifest(acquired, review, out, ids=DEV):
    records=select(read_json(acquired),ids); reviews=select(read_json(review),ids); result=[]
    for a,r in zip(records,reviews):
        if r.get('registration_reviewed') is not True or not all(str(r.get(k,'')).strip() for k in ['patient','patient_identity_source','reviewer','coordinate_source','review_notes']): raise ValueError(f'{a["accession"]}: manual identity and registration approval required')
        meta=read_json(r['projection']); qc=read_json(r['registration_report']); image=Path(meta['image']).resolve()
        if qc['inside_fraction']<.95: raise ValueError('Registration in-bounds below provisional 95% gate; correct transform and rerun QC')
        if qc['image_identity']!=file_identity(image) or qc['cells_identity']!=file_identity(a['cells']): raise ValueError('QC inputs changed; rerun registration')
        if qc['pixel_um']!=meta['pixel_um'] or qc['origin_um']!=meta['origin_um'] or qc['image_shape']!=meta['shape']: raise ValueError('QC/projection transform mismatch')
        if not all(Path(p).is_file() for p in [a['matrix'],a['cells'],image]): raise FileNotFoundError(a['accession'])
        result.append(dict(patient=r['patient'],slide=a['accession'],matrix=str(Path(a['matrix']).resolve()),cells=str(Path(a['cells']).resolve()),image=str(image),pixel_um=meta['pixel_um'],origin_um=meta['origin_um'],registration_reviewed=True,coordinate_source=r['coordinate_source'],patient_identity_source=r['patient_identity_source'],reviewer=r['reviewer'],review_notes=r['review_notes']))
    if len({r['patient'] for r in result})!=len(ids): raise ValueError('Expected independent patient IDs for this specific cohort; investigate duplicate grouping rather than inventing IDs')
    write_json(out,result); log(f'[manifest] {len(result)} reviewed slides / {len(set(r["patient"] for r in result))} patient IDs; assay-centroid inference only')


def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='mode',required=True)
    q=s.add_parser('external'); q.add_argument('--catalog',required=True); q.add_argument('--out',required=True)
    q=s.add_parser('panel'); q.add_argument('--development',required=True); q.add_argument('--external',required=True); q.add_argument('--candidates',default='resources/human_candidates.json'); q.add_argument('--out',required=True)
    q=s.add_parser('pilot'); q.add_argument('--catalog',required=True); q.add_argument('--acquired',required=True); q.add_argument('--out',required=True); q.add_argument('--samples',nargs='+',default=list(PILOT),choices=DEV); q.add_argument('--level',type=int,default=1); q.add_argument('--channel',type=int); q.add_argument('--pixel-um',type=float); q.add_argument('--origin-um',type=float,nargs=2,default=[0.,0.])
    q=s.add_parser('manifest'); q.add_argument('--acquired',required=True); q.add_argument('--review',required=True); q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.mode=='external': acquire_external(a.catalog,a.out)
    elif a.mode=='panel': panel(a.development,a.external,a.candidates,a.out)
    elif a.mode=='pilot': pilot(a.catalog,a.acquired,a.out,a.samples,a.level,a.channel,a.pixel_um,a.origin_um)
    else: reviewed_manifest(a.acquired,a.review,a.out)


if __name__=='__main__': main()
