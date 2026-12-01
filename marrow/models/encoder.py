from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn

from marrow.common import describe, digest, log, seed_all


class PatchEncoder(ABC):
    @abstractmethod
    def fit(self, tissues): ...

    @abstractmethod
    def transform(self, tissues): ...


class MaskedAutoencoder(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.size = size
        self.encoder = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.AvgPool2d(2),
                                     nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(4),
                                     nn.Flatten(), nn.Linear(512, width), nn.LayerNorm(width))
        self.decoder = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, size*size), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x)).reshape(-1, 1, self.size, self.size)


class MorphologyEncoder(PatchEncoder):
    def __init__(self, cfg, device, seed):
        self.cfg, self.device, self.seed = cfg, device, seed
        self.kind = cfg['encoder']['kind']
        self.model = None
        self.mean = None
        self.scale = None
        if self.kind == 'masked_cnn':
            seed_all(seed)
            self.model = MaskedAutoencoder(cfg['data']['patch_size'], cfg['encoder']['width']).to(device)
        elif self.kind == 'torchscript':
            path = cfg['encoder']['path']
            if digest(path) != cfg['encoder']['sha256']:
                raise ValueError('External encoder hash mismatch')
            self.model = torch.jit.load(path, map_location=device).eval()
        elif self.kind != 'handcrafted':
            raise ValueError(f'Unknown encoder {self.kind}')

    def fit(self, tissues):
        log(f'[encoder] {self.kind}, fitting patients={len({t.patient for t in tissues})}')
        if self.kind != 'masked_cnn':
            self.fit_scaler(tissues)
            return self
        rng = np.random.default_rng(self.seed)
        settings = self.cfg['encoder']
        opt = torch.optim.AdamW(self.model.parameters(), lr=settings['lr'])
        self.model.train()
        for epoch in range(settings['epochs']):
            losses = []
            for t in tissues:
                ids = rng.permutation(len(t.ids))[:settings['max_cells_per_slide']]
                for batch in np.array_split(ids, max(1, int(np.ceil(len(ids)/settings['batch_size'])))):
                    x = torch.as_tensor(t.patches[batch], device=self.device)
                    coarse = torch.rand((len(x), 1, 4, 4), device=self.device) < .45
                    mask = nn.functional.interpolate(coarse.float(), size=x.shape[-2:], mode='nearest').bool()
                    if not mask.any():
                        continue
                    pred = self.model(x.masked_fill(mask, 0))
                    loss = ((pred-x)**2)[mask].mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                    losses.append(float(loss.detach()))
            log(f'[encoder] epoch={epoch+1} masked_reconstruction_mse={np.mean(losses):.6f}, batches={len(losses)}')
        self.model.eval()
        self.fit_scaler(tissues)
        return self

    @torch.no_grad()
    def raw_embeddings(self, tissues):
        result = {}
        for t in tissues:
            if self.kind == 'handcrafted':
                x = t.morphology
            else:
                self.model.eval()
                rows = []
                for batch in np.array_split(t.patches, max(1, int(np.ceil(len(t.ids)/self.cfg['encoder']['batch_size'])))):
                    z = torch.as_tensor(batch, device=self.device)
                    z = self.model.encoder(z) if self.kind == 'masked_cnn' else self.model(z)
                    if z.ndim != 2 or z.shape[0] != len(batch):
                        raise ValueError('Encoder must emit [batch, embedding_dim]')
                    rows.append(z.cpu().numpy())
                x = np.column_stack([t.morphology, np.concatenate(rows)])
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite embedding')
            result[t.slide] = x.astype(np.float32)
            describe(f'[encoder] {t.slide} output', x)
        return result

    def fit_scaler(self, tissues):
        raw = self.raw_embeddings(tissues)
        # Equal patient influence in feature scaling.
        patients = sorted({t.patient for t in tissues})
        means, seconds = [], []
        for patient in patients:
            x = np.concatenate([raw[t.slide] for t in tissues if t.patient == patient]).astype(np.float64)
            means.append(x.mean(0))
            seconds.append((x*x).mean(0))
        mean = np.mean(means, axis=0)
        scale = np.sqrt(np.maximum(np.mean(seconds, axis=0)-mean**2, 1e-8))
        self.mean, self.scale = mean.astype(np.float32), scale.astype(np.float32)
        log(f'[encoder] fit-only scaler: features={len(mean)}, constant_or_near_constant={(scale<=1e-4).sum()}')

    def transform(self, tissues):
        if self.mean is None:
            raise RuntimeError('Fit or restore the training scaler before transforming')
        result = {}
        for key, x in self.raw_embeddings(tissues).items():
            result[key] = np.clip((x-self.mean)/self.scale, -10, 10).astype(np.float32)
            describe(f'[encoder] {key} standardized', result[key])
        return result

    def state(self):
        return dict(model=self.model.state_dict() if self.kind == 'masked_cnn' else None,
                    mean=torch.from_numpy(self.mean), scale=torch.from_numpy(self.scale))

    def restore(self, state):
        self.mean = state['mean'].cpu().numpy()
        self.scale = state['scale'].cpu().numpy()
        if self.kind == 'masked_cnn':
            self.model.load_state_dict(state['model'])
            self.model.eval()
