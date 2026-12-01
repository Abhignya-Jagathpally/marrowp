"""Frozen, count-based molecular targets; the union is derived, never independently fitted."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse


class ProgramPanel:
    names = ('wnt_core', 'adhesion_survival', 'pc_stress_survival', 't_exhaustion', 'cytotoxicity')
    scales = (0, 30, 64)

    def __init__(self, registry=None):
        path = registry or Path(__file__).resolve().parents[1] / 'biology/screen/registry.json'
        source = json.loads(Path(path).read_text())
        self.genes = tuple(source['denominator'])
        self.programs = {name: tuple(source['programs'][name]) for name in self.names}
        flat = [g for program in self.programs.values() for g in program]
        if len(self.genes) != 5001 or len(set(self.genes)) != 5001:
            raise ValueError('Frozen 5001-gene denominator required')
        if len(flat) != len(set(flat)) or set(flat) - set(self.genes):
            raise ValueError('Atomic program sets must be disjoint and measured')
        if set(source['programs']['wnt_camdr']) != set(self.programs['wnt_core'] + self.programs['adhesion_survival']):
            raise ValueError('Wnt/adhesion union mismatch')
        self.matrix = sparse.csr_matrix([[int(g in self.programs[p]) for p in self.names] for g in self.genes])
        print(f'[programs] panel={len(self.genes)} atomic={len(self.names)} genes={len(flat)} scales_um={self.scales}', flush=True)

    def aggregate(self, counts, genes, xy, centers):
        counts = sparse.csr_matrix(counts)
        if len(genes) != len(set(genes)) or counts.shape != (len(xy), len(genes)):
            raise ValueError('Duplicate genes or incompatible coordinates')
        if not np.isfinite(counts.data).all() or (counts.data < 0).any() or not np.equal(counts.data,np.floor(counts.data)).all():
            raise ValueError('Integer counts required')
        if not np.isfinite(xy).all() or len(set(centers)) != len(centers) or min(centers) < 0 or max(centers) >= len(xy):
            raise ValueError('Invalid centers or coordinates')
        index = {g:i for i,g in enumerate(genes)}
        if set(self.genes) - set(index):
            raise ValueError('Frozen denominator incomplete')
        x = counts[:, [index[g] for g in self.genes]].astype(np.int64)
        totals = np.asarray(x.sum(axis=1)).ravel()
        numerators = (x @ self.matrix).toarray()
        tree = cKDTree(xy)
        outputs, depths = [], []
        for r in self.scales:
            if r == 0:
                n, d = numerators[centers], totals[centers]
            else:
                n, d = [], []
                for chunk in np.array_split(centers, max(1, (len(centers)+1023)//1024)):
                    rows = tree.query_ball_point(xy[chunk], r)
                    n.extend(numerators[j].sum(0) for j in rows)
                    d.extend(totals[j].sum() for j in rows)
                n, d = np.asarray(n), np.asarray(d)
            y = np.log1p(np.divide(10000*n, d[:,None], out=np.full(n.shape,np.nan), where=d[:,None]>0))
            outputs.append(y); depths.append(d)
            print(f'[targets] radius={r} centers={len(centers)} measured={(d>0).sum()} median_depth={np.median(d):.1f}', flush=True)
        return np.stack(outputs,axis=1), np.stack(depths,axis=1)

    @staticmethod
    def with_union(atomic):
        union = np.log1p(np.expm1(atomic[...,0]) + np.expm1(atomic[...,1]))
        return np.concatenate([union[...,None], atomic],axis=-1)
