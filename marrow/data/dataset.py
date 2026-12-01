from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import zoom, sobel
from scipy.spatial import cKDTree

from marrow.common import describe, log
from marrow.data.graph import SpatialGraph
from marrow.data.xenium import XeniumReader


@dataclass
class Tissue:
    patient: str
    slide: str
    ids: np.ndarray
    xy: np.ndarray
    patches: np.ndarray
    morphology: np.ndarray
    graph: SpatialGraph
    counts: np.ndarray | None
    cell_types: np.ndarray | None

    @property
    def geometry(self):
        return np.log1p(self.graph.degree)


class NuclearPatches:
    def __init__(self, patch_um, size, require_mask):
        self.patch_um, self.size, self.require_mask = patch_um, size, require_mask
        if patch_um <= 0 or size < 8:
            raise ValueError('Invalid patch dimensions')

    def extract(self, slide, mask_path):
        image = slide.image
        mask = np.load(mask_path, mmap_mode='r', allow_pickle=False) if mask_path else None
        if mask is None and self.require_mask:
            raise ValueError('Registered DAPI-derived integer instance mask required')
        if mask is not None and (mask.shape != image.shape or mask.dtype.kind not in 'iu'):
            raise ValueError('Mask must match image and contain integer instance labels')
        stride = max(1, int(np.sqrt(image.size / 200000)))
        lo, hi = np.quantile(image[::stride, ::stride], [.01, .995])
        if not np.isfinite([lo, hi]).all() or hi <= lo:
            raise ValueError('Degenerate DAPI dynamic range')
        radius = max(2, int(round(self.patch_um / (2 * slide.pixel_um))))
        centers = np.rint((slide.xy - slide.origin) / slide.pixel_um).astype(int)
        keep = np.zeros(len(centers), bool)
        patches, features = [], []
        labels_used = set()
        log(f'[patches] {slide.slide}: image={image.shape}, centers={len(centers)}, radius_px={radius}, intensity_quantiles={lo:.4g},{hi:.4g}')
        for i, (x, y) in enumerate(centers):
            if x-radius < 0 or y-radius < 0 or x+radius >= image.shape[1] or y+radius >= image.shape[0]:
                continue
            region = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
            raw = np.asarray(image[region], np.float32)
            if not np.isfinite(raw).all():
                continue
            patch = np.clip((raw-lo)/(hi-lo), 0, 1)
            if mask is not None:
                label = int(mask[y, x])
                if label <= 0 or label in labels_used:
                    continue
                selected = mask[region] == label
                if selected.sum() < 4 or selected[0].any() or selected[-1].any() or selected[:, 0].any() or selected[:, -1].any():
                    continue
                labels_used.add(label)
            else:
                yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
                selected = xx**2 + yy**2 <= (radius * .7)**2
            pixels = patch[selected]
            masked = patch * selected
            resized = zoom(masked, self.size / masked.shape[0], order=1)
            if resized.shape != (self.size, self.size):
                raise RuntimeError('Unexpected resized patch dimensions')
            features.append([pixels.mean(), pixels.std(), *np.quantile(pixels, [.1,.5,.9]),
                             selected.sum()*slide.pixel_um**2, np.hypot(sobel(masked, axis=0), sobel(masked, axis=1)).mean(),
                             selected.mean()])
            patches.append(resized)
            keep[i] = True
        if not keep.any():
            raise ValueError(f'{slide.slide}: no eligible image-derived nuclei')
        p = np.asarray(patches, np.float32)[:, None]
        f = np.asarray(features, np.float32)
        log(f'[patches] after: accepted={keep.sum()}/{len(keep)}, rejected={(~keep).sum()}, mask={mask is not None}')
        describe('[patches] tensor', p)
        describe('[patches] handcrafted', f)
        return p, f, keep


class CohortReader:
    def __init__(self, cfg, registry):
        self.cfg, self.registry = cfg, registry

    def load(self, manifest, measured=True):
        manifest = Path(manifest)
        rows = json.loads(manifest.read_text())
        if not rows or len({r['slide'] for r in rows}) != len(rows):
            raise ValueError('Nonempty manifest with unique slide IDs required')
        reader = XeniumReader()
        cfg = self.cfg['data']
        extractor = NuclearPatches(cfg['patch_um'], cfg['patch_size'], cfg['require_mask'])
        tissues = []
        for row in rows:
            slide = reader.read(row, manifest.parent, measured)
            mask_path = manifest.parent / row['mask'] if row.get('mask') else None
            patches, morphology, keep = extractor.extract(slide, mask_path)
            counts = self.registry.counts(slide)[keep] if measured else None
            graph = SpatialGraph(slide.xy[keep], cfg['radii'], cfg['max_neighbors'], cfg['target_radius'])
            tissues.append(Tissue(slide.patient, slide.slide, slide.ids[keep], slide.xy[keep], patches,
                                  morphology, graph, counts, slide.cell_types[keep] if slide.cell_types is not None else None))
        log(f'[cohort] slides={len(tissues)}, patients={len({t.patient for t in tissues})}, nuclei={sum(len(t.ids) for t in tissues)}; no RNA-based image filtering')
        return tissues

    @staticmethod
    def panel_report(manifests):
        intersection = None
        result = []
        for manifest in map(Path, manifests):
            rows = json.loads(manifest.read_text())
            for row in rows:
                counts, genes, ids = XeniumReader.matrix(manifest.parent / row['matrix'])
                panel = set(genes)
                intersection = panel if intersection is None else intersection & panel
                result.append(dict(slide=row['slide'], patient=row['patient'], panel_size=len(panel), cells=len(ids), nnz=counts.nnz))
                log(f'[panel] {row["slide"]}: {len(panel)} genes, {len(ids)} cells; intersection={len(intersection)}')
        return dict(slides=result, intersection=sorted(intersection or []))
