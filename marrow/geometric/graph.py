"""Physical, slide-local diffusion operators on sampled anchor locations."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
import torch


@dataclass
class TissueGraph:
    transition: sparse.csr_matrix
    edges: np.ndarray
    lengths: np.ndarray
    diagnostics: dict

    @classmethod
    def build(cls, xy, radius=128., neighbors=12):
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError('Expected finite physical coordinates [N,2]')
        if radius <= 0 or neighbors < 1:
            raise ValueError('Positive graph radius and neighbor count required')
        n = len(xy)
        d, j = cKDTree(xy).query(xy, k=min(neighbors + 1, n), distance_upper_bound=radius)
        d, j = np.asarray(d).reshape(n, -1), np.asarray(j).reshape(n, -1)
        i = np.broadcast_to(np.arange(n)[:, None], j.shape)
        keep = (j < n) & (i != j) & np.isfinite(d)
        w = np.exp(-0.5 * (d[keep] / (radius / 2))**2)
        a = sparse.csr_matrix((w, (i[keep], j[keep])), shape=(n, n))
        a = a.maximum(a.T).tocsr()
        degree = np.asarray(a.sum(1)).ravel()
        isolated = degree == 0
        walk = sparse.diags(1 / np.where(isolated, 1, degree)) @ a + sparse.diags(isolated.astype(float))
        p = ((sparse.eye(n) + walk) * 0.5).tocsr()
        upper = sparse.triu(a, k=1).tocoo()
        edges = np.column_stack((upper.row, upper.col)).astype(np.int64)
        lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
        stats = dict(nodes=n, edges=len(edges), isolated=int(isolated.sum()), components=int(connected_components(a, directed=False, return_labels=False)), median_degree=float(np.median(a.getnnz(axis=1))), median_edge_um=float(np.median(lengths)) if len(lengths) else None, max_edge_um=float(lengths.max()) if len(lengths) else None, edges_le30=int((lengths<=30).sum()), edges_le64=int((lengths<=64).sum()))
        return cls(p, edges, lengths, stats)

    def features(self, x, mode='wavelet'):
        """Signed bands retain boundaries; do not assert that biological diffusion occurred."""
        x = np.asarray(x, dtype=np.float32)
        h1 = self.transition @ x
        h2 = self.transition @ h1
        h4 = self.transition @ (self.transition @ h2)
        if mode == 'local':
            return x
        if mode == 'lowpass':
            return np.concatenate((x,h1,h2,h4),axis=1).astype('float32')
        if mode == 'wavelet':
            return np.concatenate((x-h1,h1-h2,h2-h4,h4),axis=1).astype('float32')
        raise ValueError(mode)

    def torch(self, device, identity=False):
        p = sparse.eye(self.transition.shape[0], format='csr') if identity else self.transition
        return GraphOperator(p, device)


class GraphOperator:
    """Fixed graph, batched gather-and-sum supports forward-mode AD in MeanFlow."""
    def __init__(self, transition, device):
        coo = transition.tocoo()
        self.n = transition.shape[0]
        self.row = torch.as_tensor(coo.row, device=device, dtype=torch.long)
        self.col = torch.as_tensor(coo.col, device=device, dtype=torch.long)
        self.weight = torch.as_tensor(coo.data, device=device, dtype=torch.float32)
        self.diag = torch.as_tensor(transition.diagonal(), device=device, dtype=torch.float32)
        self.row_sq = torch.as_tensor(np.asarray(transition.power(2).sum(1)).ravel(), device=device, dtype=torch.float32)

    def apply(self, x):
        # [batch, node, feature]; a gather/add rather than sparse.mm for JVP support.
        v = x[:, self.col, :] * self.weight[None,:,None]
        return torch.index_add(torch.zeros_like(x), 1, self.row, v)

    def noise(self, eps, rho):
        if not 0 <= rho < 0.5:
            raise ValueError('rho must be in [0,0.5)')
        if rho == 0:
            return eps
        variance = (1-rho)**2 + 2*rho*(1-rho)*self.diag + rho**2*self.row_sq
        return ((1-rho)*eps + rho*self.apply(eps)) / variance.sqrt()[None,:,None]
