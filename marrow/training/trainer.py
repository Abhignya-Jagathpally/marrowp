import numpy as np
import torch

from marrow.common import log, seed_all, describe
from marrow.models.morphospatial import MechanismDecoder, count_nll


class GraphBatcher:
    def __init__(self, tissue, embedding, device):
        self.t, self.x, self.device = tissue, embedding, device

    def get(self, idx):
        indices = self.t.graph.indices[idx]
        mask = indices >= 0
        neighbors = self.x[np.maximum(indices, 0)]
        neighbors = np.where(mask[..., None], neighbors, 0)
        items = (self.t.geometry[idx], self.x[idx], neighbors, self.t.graph.distances[idx], mask)
        return tuple(torch.as_tensor(x, device=self.device) for x in items)


def control_embedding(t, x, variant, seed):
    rng = np.random.default_rng(seed)
    if variant == 'shuffled':
        return x[rng.permutation(len(x))]
    if variant == 'shifted':
        from scipy.spatial import cKDTree
        low, span = t.xy.min(0), np.maximum(np.ptp(t.xy, axis=0), 1e-6)
        shifted = (t.xy-low + span*np.array([.43,.37])) % span + low
        distance, idx = cKDTree(t.xy).query(shifted)
        log(f'[control] {t.slide} approximate wrapped displacement: median match distance={np.median(distance):.2f}um, unique matches={len(set(idx))}/{len(idx)}')
        return x[idx]
    return x


class Trainer:
    def __init__(self, cfg, registry, device, seed):
        self.cfg, self.registry, self.device, self.seed = cfg, registry, device, seed

    def model(self, dim, variant):
        return MechanismDecoder(dim, len(self.cfg['data']['radii']), self.registry.membership(),
                                self.cfg['model']['width'], variant).to(self.device)

    def fit(self, tissues, embeddings, variant):
        seed_all(self.seed)
        rng = np.random.default_rng(self.seed)
        model = self.model(next(iter(embeddings.values())).shape[1], variant)
        train = self.cfg['training']
        counts = {t.slide: t.counts.copy() for t in tissues}
        if variant == 'shuffled_counts':
            for t in tissues:
                valid = np.flatnonzero(counts[t.slide].sum(1) > 0)
                counts[t.slide][valid] = counts[t.slide][rng.permutation(valid)]
        batchers = {t.slide: GraphBatcher(t, control_embedding(t, embeddings[t.slide], variant, self.seed+i), self.device)
                    for i,t in enumerate(tissues)}
        valid = {t.slide: np.flatnonzero(counts[t.slide].sum(1) > 0) for t in tissues}
        patient_slides = {p: [t for t in tissues if t.patient == p and len(valid[t.slide])] for p in sorted({t.patient for t in tissues})}
        if any(not v for v in patient_slides.values()):
            raise ValueError('Fit patient has no measured transcripts')
        prior = []
        for slides in patient_slides.values():
            c = np.concatenate([counts[t.slide][valid[t.slide]] for t in slides])
            prior.append((c / c.sum(1, keepdims=True)).mean(0))
        prior = np.maximum(np.mean(prior, axis=0), 1e-6)
        prior /= prior.sum()
        model.log_prior.copy_(torch.as_tensor(np.log(prior), device=self.device))
        describe('[fit] fit-patient transcript prior', prior)
        opt = torch.optim.AdamW(model.parameters(), lr=train['lr'], weight_decay=train['weight_decay'])
        log(f'[fit] {variant}: patients={len(patient_slides)}, measured_cells={sum(map(len,valid.values()))}, params={sum(p.numel() for p in model.parameters())}')
        for epoch in range(train['epochs']):
            losses = []
            model.train()
            # Every optimizer round samples the same number of cells per patient, independent of tissue size.
            for step in range(train['steps_per_epoch']):
                opt.zero_grad()
                total_loss = 0.
                for p, slides in patient_slides.items():
                    sizes = np.array([len(valid[t.slide]) for t in slides], float)
                    t = slides[rng.choice(len(slides), p=sizes/sizes.sum())]
                    idx = rng.choice(valid[t.slide], train['batch_size'], replace=len(valid[t.slide]) < train['batch_size'])
                    c = torch.as_tensor(counts[t.slide][idx], device=self.device)
                    prob, concentration = model(*batchers[t.slide].get(idx))
                    loss = (count_nll(c, prob, concentration) / c.sum(1).clamp_min(1)).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite count loss')
                    (loss / len(patient_slides)).backward()
                    total_loss += float(loss.detach()) / len(patient_slides)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step(); losses.append(total_loss)
            log(f'[fit] {variant}: epoch={epoch+1}/{train["epochs"]}, nll_per_transcript={np.mean(losses):.6f}, concentration={float(model.log_concentration.detach().clamp(-4,9).exp()):.4f}, sampled_cells={train["steps_per_epoch"]*train["batch_size"]*len(patient_slides)}')
        return model.eval()

    @torch.no_grad()
    def predict(self, model, tissue, embedding, variant):
        batcher = GraphBatcher(tissue, control_embedding(tissue, embedding, variant, self.seed), self.device)
        model.eval()
        result = []
        for idx in np.array_split(np.arange(len(tissue.ids)), max(1, int(np.ceil(len(tissue.ids)/self.cfg['training']['batch_size'])))):
            result.append(model(*batcher.get(idx))[0].cpu().numpy())
        result = np.concatenate(result)
        if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1, atol=1e-5):
            raise ValueError('Invalid predicted distribution')
        describe(f'[predict] {variant} {tissue.slide}', result)
        return result
