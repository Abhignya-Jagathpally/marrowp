import json
from pathlib import Path

import numpy as np

from marrow.common import log, describe


class ProgramRegistry:
    """A frozen denominator universe and mutually exclusive count categories."""

    def __init__(self, spec):
        self.spec = spec
        self.universe = list(spec['universe'])
        self.programs = spec['programs']
        if not self.universe or len(set(self.universe)) != len(self.universe):
            raise ValueError('Universe must contain unique gene symbols')
        if not self.programs or any(not v['weights'] for v in self.programs.values()):
            raise ValueError('Empty program registry')
        self.genes = sorted({g for p in self.programs.values() for g in p['weights']})
        if not set(self.genes) < set(self.universe):
            raise ValueError('All target genes and at least one other gene must be in universe')
        self.categories = self.genes + ['__other__']
        self.names = list(self.programs)
        self.weights = np.array([[self.programs[p]['weights'].get(g, 0.) for g in self.genes] + [0.]
                                 for p in self.names], dtype=np.float32)
        if not np.isfinite(self.weights).all() or not np.abs(self.weights).sum(1).all():
            raise ValueError('Invalid program weights')
        if any(v.get('transform', 'abundance') not in ('abundance', 'signed_log') for v in self.programs.values()):
            raise ValueError('Unknown transform')
        for k, p in enumerate(self.names):
            if self.programs[p].get('transform', 'abundance') == 'abundance' and (self.weights[k] < 0).any():
                raise ValueError('Abundance weights must be nonnegative')
        log(f'[registry] universe={len(self.universe)}, categories={len(self.categories)}, programs={len(self.names)}')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def counts(self, slide):
        index = {g: i for i, g in enumerate(slide.genes)}
        missing = set(self.universe) - index.keys()
        if missing:
            raise ValueError(f'{slide.slide}: missing frozen universe genes {sorted(missing)}')
        log(f'[counts] before: {slide.counts.shape}, nnz={slide.counts.nnz}')
        selected = slide.counts[:, [index[g] for g in self.genes]].toarray().astype(np.float64)
        total = np.asarray(slide.counts[:, [index[g] for g in self.universe]].sum(1)).ravel().astype(np.float64)
        result = np.column_stack([selected, total - selected.sum(1)]).astype(np.float32)
        if (result < 0).any():
            raise ValueError('Negative residual count')
        describe('[counts] after categories', result)
        log(f'[counts] depth zero={(total == 0).sum()}/{len(total)}, median depth={np.median(total):.1f}')
        return result

    def scores(self, proportions):
        result = []
        for k, name in enumerate(self.names):
            if self.programs[name].get('transform', 'abundance') == 'signed_log':
                value = np.log1p(1e4 * proportions) @ self.weights[k]
            else:
                value = np.log1p(1e4 * (proportions @ self.weights[k]))
            result.append(value)
        return np.column_stack(result)

    def membership(self):
        membership = (self.weights != 0).T.astype(np.float32)
        membership = np.column_stack([membership, (membership.sum(1) == 0).astype(np.float32)])
        return membership / membership.sum(1, keepdims=True)

    def endpoints(self, proportions, graph, eligible):
        local = self.scores(proportions)
        neighbor, degree = graph.pool(proportions, eligible)
        contextual = self.scores(neighbor)
        # No target is defined for an empty eligible neighborhood.
        contextual[degree == 0] = np.nan
        local[~eligible] = np.nan
        result = np.column_stack([local, contextual])
        names = [f'{p}/{s}' for s in ('cell', 'neighbors') for p in self.names]
        if 'WNT5A' in self.genes and 'ROR2' in self.genes:
            ligand = self.genes.index('WNT5A')
            receptor = self.genes.index('ROR2')
            exposure, degree = graph.pool(proportions[:, [ligand]], eligible, decay=20.)
            co = np.log1p(1e8 * proportions[:, receptor] * exposure[:, 0])
            co[(degree == 0) | ~eligible] = np.nan
            result = np.column_stack([result, co])
            names.append('wnt5a_ror2_colocalization/cell')
        return result, names


def proportions(counts):
    total = counts.sum(1, keepdims=True)
    return counts / np.maximum(total, 1), total[:, 0] > 0
