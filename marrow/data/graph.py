import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse

from marrow.common import log


class SpatialGraph:
    def __init__(self, xy, radii, max_neighbors, target_radius):
        if sorted(set(radii)) != list(radii) or min(radii) <= 0 or max_neighbors < 1 or target_radius <= 0:
            raise ValueError('Invalid distance bands or neighbor cap')
        self.xy = np.asarray(xy, float)
        n = len(xy)
        tree = cKDTree(xy)
        self.indices = np.full((n, len(radii), max_neighbors), -1, dtype=np.int32)
        self.distances = np.zeros(self.indices.shape, np.float32)
        self.degree = np.zeros((n, len(radii)), np.float32)
        rows, cols, ds = [], [], []
        for i, candidates in enumerate(tree.query_ball_point(xy, max(max(radii), target_radius))):
            j = np.asarray(candidates, dtype=int)
            j = j[j != i]
            d = np.linalg.norm(xy[j] - xy[i], axis=1)
            order = np.lexsort((j, d))
            j, d = j[order], d[order]
            keep = d <= target_radius
            rows.extend([i] * int(keep.sum())); cols.extend(j[keep]); ds.extend(d[keep])
            lower = 0.
            for b, upper in enumerate(radii):
                keep = (d > lower) & (d <= upper)
                self.degree[i, b] = keep.sum()
                selected = j[keep][:max_neighbors]
                self.indices[i, b, :len(selected)] = selected
                self.distances[i, b, :len(selected)] = d[keep][:max_neighbors]
                lower = upper
        self.adj = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))
        self.weighted = sparse.csr_matrix((np.exp(-np.asarray(ds) / 20.).astype(np.float32), (rows, cols)), shape=(n, n))
        log(f'[graph] {n} nodes -> bands={radii}, true_edges={self.degree.sum(0).astype(int).tolist()}, '
            f'kept_edges={(self.indices >= 0).sum((0,2)).tolist()}, empty_bands={(self.degree == 0).sum(0).tolist()}, '
            f'target_edges={self.adj.nnz}')

    def pool(self, values, eligible, decay=None):
        if decay not in (None, 20.):
            raise ValueError('Only frozen 20 um kernel implemented')
        a = self.adj if decay is None else self.weighted
        weights = np.asarray(eligible, np.float32)
        degree = a @ weights
        mean = (a @ (np.nan_to_num(values) * weights[:, None])) / np.maximum(degree[:, None], 1e-12)
        return mean, degree
