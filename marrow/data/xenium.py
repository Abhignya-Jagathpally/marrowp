from dataclasses import dataclass
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def log(message):
    print(message, flush=True)


@dataclass
class Slide:
    patient: str
    slide: str
    ids: np.ndarray
    xy: np.ndarray
    image: np.ndarray
    pixel_um: float
    origin: np.ndarray
    counts: sparse.csr_matrix | None = None
    genes: np.ndarray | None = None
    cell_types: np.ndarray | None = None


class XeniumReader:
    @staticmethod
    def matrix(path):
        with h5py.File(path, 'r') as f:
            m = f['matrix']
            counts = sparse.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=tuple(m['shape'][:])).T.tocsr()
            genes = m['features/name'].asstr()[:]
            ids = m['barcodes'].asstr()[:]
            if 'feature_type' in m['features']:
                keep = m['features/feature_type'].asstr()[:] == 'Gene Expression'
                counts, genes = counts[:, keep], genes[keep]
        if not np.isfinite(counts.data).all() or (counts.data < 0).any() or not np.equal(counts.data, np.floor(counts.data)).all():
            raise ValueError('Expected nonnegative integer transcript counts')
        if len(set(genes)) != len(genes) or len(set(ids)) != len(ids):
            raise ValueError('Duplicate gene names or barcodes; resolve explicitly')
        return counts, genes, ids

    def read(self, row, base, require_counts=True):
        path = lambda key: base / row[key]
        log(f"[read] {row['slide']}: cell coordinates and image")
        cells_path = path('cells')
        cells = pd.read_parquet(cells_path) if cells_path.suffix == '.parquet' else pd.read_csv(cells_path, dtype={'cell_id': str})
        if cells.cell_id.isna().any(): raise ValueError('Missing cell identifiers')
        cells['cell_id'] = cells.cell_id.astype(str)
        if cells.cell_id.duplicated().any():
            raise ValueError('Duplicate cell_id')
        ids = cells.cell_id.to_numpy(str)
        xy = cells[['x_centroid', 'y_centroid']].to_numpy(float)
        image = np.load(path('image'), mmap_mode='r', allow_pickle=False)
        if image.ndim != 2 or not np.issubdtype(image.dtype, np.number):
            raise ValueError('Image must be a numeric 2D DAPI .npy projection')
        scale = float(row['pixel_um'])
        origin = np.asarray(row['origin_um'], dtype=float)
        if not np.isfinite(xy).all() or not np.isfinite(origin).all() or origin.shape != (2,) or not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid coordinate transform')
        counts = genes = None
        if require_counts:
            counts, genes, barcodes = self.matrix(path('matrix'))
            index = pd.Index(barcodes).get_indexer(ids)
            if (index < 0).any():
                raise ValueError('Coordinates contain IDs absent from count matrix')
            counts = counts[index]
            log(f'[read] aligned counts {counts.shape}, nnz={counts.nnz}')
        log(f'[read] {len(ids)} cells, image={image.shape}, pixel_um={scale}')
        return Slide(str(row['patient']), str(row['slide']), ids, xy, image, scale, origin, counts, genes,
                     cells['cell_type'].fillna('unknown').to_numpy(str) if require_counts and 'cell_type' in cells else None)

    def manifest(self, path, require_counts=True):
        path = Path(path)
        rows = json.loads(path.read_text())
        if not rows or len({r['slide'] for r in rows}) != len(rows):
            raise ValueError('Manifest must have unique slide IDs')
        for row in rows:
            yield self.read(row, path.parent, require_counts)

