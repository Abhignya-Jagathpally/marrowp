import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marrow.common import log
from marrow.evaluation.metrics import measured, records


class EndpointBaseline:
    """Direct endpoint comparators; unlike the count model, outputs need not be coherent."""
    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed

    @staticmethod
    def features(tissue, embedding):
        idx = tissue.graph.indices
        mask = idx >= 0
        n = embedding[np.maximum(idx, 0)] * mask[..., None]
        mean = n.sum(2) / np.maximum(mask.sum(2, keepdims=True), 1)
        return np.column_stack([tissue.geometry, embedding, mean.reshape(len(embedding), -1)])

    def run(self, fit, held, embeddings, registry, fold):
        x = np.concatenate([self.features(t, embeddings[t.slide]) for t in fit])
        y = np.concatenate([measured(t, registry)[0] for t in fit])
        groups = np.concatenate([[t.patient]*len(t.ids) for t in fit])
        test = {t.slide: self.features(t, embeddings[t.slide]) for t in held}
        output = {t.slide: np.full((len(t.ids), y.shape[1]), np.nan) for t in held}
        for k in range(y.shape[1]):
            ok = np.isfinite(y[:, k])
            if not ok.any():
                continue
            patients, counts = np.unique(groups[ok], return_counts=True)
            sizes = dict(zip(patients, counts))
            w = np.array([1/sizes[p] for p in groups[ok]])
            w *= len(w)/w.sum()
            if self.kind == 'ridge_endpoint':
                model = make_pipeline(StandardScaler(), Ridge(alpha=100.))
                model.fit(x[ok], y[ok,k], standardscaler__sample_weight=w, ridge__sample_weight=w)
            else:
                model = HistGradientBoostingRegressor(loss='absolute_error', max_iter=60, max_leaf_nodes=15,
                                                      l2_regularization=1., random_state=self.seed, early_stopping=False)
                model.fit(x[ok], y[ok,k], sample_weight=w)
            for t in held:
                pred = model.predict(test[t.slide])
                # All endpoints except signed scores are nonnegative; use observed endpoint definition, not test ranges.
                if k == 2*len(registry.names) or registry.programs[registry.names[k % len(registry.names)]].get('transform','abundance')=='abundance':
                    pred = np.maximum(pred, 0)
                output[t.slide][:,k] = pred
        log(f'[baseline] {self.kind}: fit={x.shape}, endpoints={y.shape[1]}, test_slides={len(held)}')
        return [records(t, measured(t,registry)[1], measured(t,registry)[0], output[t.slide], self.kind, fold) for t in held]
