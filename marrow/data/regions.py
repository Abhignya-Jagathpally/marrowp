"""Nonoverlapping physical tiles. Counts are pooled only for supervision."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy import sparse
from scipy.ndimage import zoom, sobel
from scipy.stats import spearmanr
import torch

from marrow.common import log, digest
from marrow.data.xenium import XeniumReader
from marrow.data.nuclear import NuclearPatchEncoder
from marrow.biology.programs import proportions


@dataclass
class Regions:
    patient: str
    slide: str
    scale: int
    grid: np.ndarray
    geometry: np.ndarray
    local: np.ndarray
    context: np.ndarray
    composition: np.ndarray | None
    counts: np.ndarray | None
    n_cells: np.ndarray
    nuclear: np.ndarray | None = None
    annotation_availability: np.ndarray | None = None


class TileEncoder:
    def __init__(self, settings):
        self.model = None
        if settings.get('torchscript'):
            path = settings['torchscript']
            if digest(path) != settings['sha256']: raise ValueError('Encoder digest mismatch')
            self.model = torch.jit.load(path, map_location='cpu').eval()
        self.size = int(settings.get('encoder_size',64))

    @torch.no_grad()
    def encode(self, tile):
        # Per-slide intensity normalization is performed before calling this method.
        gradients = np.hypot(sobel(tile,axis=0),sobel(tile,axis=1))
        f = [tile.mean(),tile.std(),*np.quantile(tile,[.1,.25,.5,.75,.9]),gradients.mean(),gradients.std(),(tile>.5).mean()]
        small = zoom(tile,(8/tile.shape[0],8/tile.shape[1]),order=1)
        # Rotation-robust spectral texture, not absolute tile coordinates.
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(small-small.mean())))**2
        yy,xx=np.indices(spectrum.shape); radius=np.hypot(yy-4,xx-4)
        f.extend([np.log1p(spectrum[(radius>=r)&(radius<r+1)].sum()) for r in range(1,6)])
        if self.model is not None:
            z = zoom(tile,(self.size/tile.shape[0],self.size/tile.shape[1]),order=1).astype(np.float32)
            x = self.model(torch.from_numpy(z)[None,None])
            if x.ndim!=2 or x.shape[0]!=1: raise ValueError('Frozen tile encoder must emit [B,D]')
            f.extend(x[0].cpu().numpy())
        result=np.asarray(f,np.float32)
        if not np.isfinite(result).all(): raise ValueError('Nonfinite tile features')
        return result


class RegionBuilder:
    def __init__(self, cfg, registry):
        self.cfg, self.registry = cfg, registry
        self.encoder = TileEncoder(cfg['regional'])
        settings=cfg['regional'].get('nuclear_patches')
        self.nuclear = NuclearPatchEncoder(seed=cfg.get('seed',7),**settings) if settings is not None else None

    def load(self, manifest, measured=True):
        manifest=Path(manifest); rows=json.loads(manifest.read_text()); output=[]
        if not rows or len({r['slide'] for r in rows})!=len(rows) or any(not r.get('patient') for r in rows): raise ValueError('Reviewed patient IDs and unique slides required')
        if not self.cfg['synthetic'] and any(not r.get('registration_reviewed',False) or not r.get('coordinate_source') for r in rows): raise ValueError('Human manifest requires registration_reviewed=true and explicit coordinate_source after manual QC')
        for row in rows:
            slide=XeniumReader().read(row,manifest.parent,measured)
            count=self.registry.counts(slide) if measured else None
            for scale in self.cfg['regional']['scales_um']:
                output.append(self.build(slide,count,int(scale)))
            del slide,count
        log(f'[regions] {len(rows)} slides, {len({r.patient for r in output})} patients, {sum(len(r.grid) for r in output)} region-scale rows')
        return output

    def build(self, slide, counts, scale):
        image=slide.image; step=max(1,int(np.sqrt(image.size/200000)))
        lo,hi=np.quantile(image[::step,::step],[.01,.995])
        if not np.isfinite([lo,hi]).all() or hi<=lo: raise ValueError('Degenerate image intensity')
        grid, inverse, sizes=np.unique(np.floor((slide.xy-slide.origin)/scale).astype(int),axis=0,return_inverse=True,return_counts=True)
        # Fixed physical grid anchored to the reviewed image origin, not an RNA-derived ROI.
        valid=[]; features=[]; nuclear=[]; patch_counts=[]
        if self.nuclear is not None:
            order=np.argsort(inverse,kind='stable'); offsets=np.r_[0,np.cumsum(sizes)]
            pixel_xy=(slide.xy-slide.origin)/slide.pixel_um
        for k,(gx,gy) in enumerate(grid):
            if sizes[k]<self.cfg['regional']['min_cells']: continue
            x0,y0=np.rint(np.array([gx,gy])*scale/slide.pixel_um).astype(int)
            x1,y1=np.rint(np.array([gx+1,gy+1])*scale/slide.pixel_um).astype(int)
            if min(x0,y0)<0 or x1>image.shape[1] or y1>image.shape[0] or min(x1-x0,y1-y0)<8: continue
            tile=np.clip((np.asarray(image[y0:y1,x0:x1],np.float32)-lo)/(hi-lo),0,1)
            if not np.isfinite(tile).all(): continue
            valid.append(k); features.append(self.encoder.encode(tile))
            if self.nuclear is not None:
                centers=pixel_xy[order[offsets[k]:offsets[k+1]]]-[x0,y0]
                z,eligible,sampled=self.nuclear.encode(tile,centers,slide.pixel_um,(gx,gy))
                nuclear.append(z); patch_counts.append((eligible,sampled))
        if not valid: raise ValueError(f'{slide.slide}: no valid {scale} um tiles')
        valid=np.asarray(valid); g=grid[valid]; local=np.stack(features); n=sizes[valid]
        # Full one-tile ring (8 neighbors), disjoint from local tile. Missing tiles are explicit geometry.
        lookup={tuple(x):i for i,x in enumerate(g)}; neighbors=[]; density=[]; pooled=[]
        for i,(x,y) in enumerate(g):
            ids=[lookup[(x+dx,y+dy)] for dx in (-1,0,1) for dy in (-1,0,1) if (dx or dy) and (x+dx,y+dy) in lookup]
            neighbors.append(len(ids)); density.append(n[ids].sum() if ids else 0)
            pooled.append(np.r_[local[ids].mean(0),local[ids].std(0)] if ids else np.zeros(2*local.shape[1]))
        geom=np.column_stack([np.log1p(n),np.asarray(neighbors),np.log1p(density)])
        context=np.asarray(pooled,np.float32)
        if self.nuclear is not None:
            pc=np.asarray(patch_counts); nuclear=np.stack(nuclear)
            # Eligibility is geometry-only; expose it to EVERY matched predictor.
            geom=np.column_stack([geom,pc[:,0]/n,np.log1p(pc[:,1])])
            log(f'[nuclear] {slide.slide} {scale}um: tiles={len(g)}, eligible_centroids={pc[:,0].sum()}, sampled={pc[:,1].sum()}, empty={sum(pc[:,1]==0)}, features={nuclear.shape}')
        else: nuclear=None
        a=sparse.csr_matrix((np.ones(len(inverse)),(inverse,np.arange(len(inverse)))),shape=(len(grid),len(inverse)))[valid]
        c=np.asarray(a@counts) if counts is not None else None
        vocabulary=self.cfg['regional'].get('cell_types',[])
        composition=None
        availability=None
        if slide.cell_types is not None and vocabulary:
            unknown=set(slide.cell_types)-set(vocabulary)
            if unknown: raise ValueError(f'Unmapped cell types: {sorted(unknown)}')
            composition=np.asarray(a@np.column_stack([slide.cell_types==v for v in vocabulary]).astype(float))/n[:,None]
            ring=[]
            for x,y in g:
                ids=[lookup[(x+dx,y+dy)] for dx in (-1,0,1) for dy in (-1,0,1) if (dx or dy) and (x+dx,y+dy) in lookup]
                ring.append(np.average(composition[ids],axis=0,weights=n[ids]) if ids else np.zeros(len(vocabulary)))
            composition=np.column_stack([composition,ring])
            if "unknown" in vocabulary:
                j=vocabulary.index("unknown")
                availability=composition[:,[j,j+len(vocabulary)]]
            else:
                availability=np.zeros((len(n),2))
        log(f'[regions] {slide.slide} scale={scale}um: grid={len(grid)} -> retained={len(g)}, cells={n.sum()}/{len(slide.ids)}, median_cells={np.median(n):.1f}, local={local.shape}, context={context.shape}, empty_rings={sum(np.array(neighbors)==0)}, pooled_counts={None if c is None else c.shape}')
        return Regions(slide.patient,slide.slide,scale,g,geom,local,context,composition,c,n,nuclear,availability)


def region_targets(region,registry):
    p,valid=proportions(region.counts)
    y=registry.scores(p); y[~valid]=np.nan
    return y


def region_reliability(region,registry,seed,repeats):
    rng=np.random.default_rng(seed); rows=[]
    for repeat in range(repeats):
        a=rng.binomial(region.counts.astype(np.int64),.5); b=region.counts-a
        pa,va=proportions(a); pb,vb=proportions(b); ya,yb=registry.scores(pa),registry.scores(pb); valid=va&vb
        for k,name in enumerate(registry.names):
            x,y=ya[valid,k],yb[valid,k]
            r=spearmanr(x,y).statistic if len(x)>3 and np.ptp(x)>0 and np.ptp(y)>0 else np.nan
            rows.append(dict(patient=region.patient,slide=region.slide,scale_um=region.scale,endpoint=name,repeat=repeat,n=len(x),split_half_spearman=r))
    return rows
