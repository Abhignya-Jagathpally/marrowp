import math

import torch
from torch import nn


class SpatialAttention(nn.Module):
    def __init__(self, width, programs, bands, conditioned):
        super().__init__()
        self.programs, self.bands = programs, bands
        self.conditioned = conditioned
        self.queries = nn.Parameter(torch.randn(programs if conditioned else 1, width) * .02)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.distance = nn.Parameter(torch.zeros(programs if conditioned else 1, bands))
        self.gate = nn.Linear(width, programs * bands)

    def forward(self, center, neighbors, distances, mask):
        b, r, k, h = neighbors.shape
        q = self.q(center)[:, None, :] + self.queries[None]
        keys, values = self.k(neighbors), self.v(neighbors)
        score = torch.einsum('bph,brkh->bprk', q, keys) / math.sqrt(h)
        score = score - nn.functional.softplus(self.distance)[None, :, :, None] * distances[:, None] / 30
        score = score.masked_fill(~mask[:, None], -1e4)
        weight = score.softmax(-1) * mask[:, None]
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        context = torch.einsum('bprk,brkh->bprh', weight, values)
        gate = self.gate(center).reshape(b, self.programs, self.bands).sigmoid()
        return (context * gate[..., None]).sum(2) / self.bands


class MechanismDecoder(nn.Module):
    def __init__(self, embedding_dim, bands, membership, width, variant):
        super().__init__()
        self.variant = variant
        self.register_buffer('membership', torch.as_tensor(membership, dtype=torch.float32))
        categories, programs = membership.shape
        self.programs = programs
        self.local = nn.Sequential(nn.Linear(embedding_dim, width), nn.LayerNorm(width), nn.GELU())
        self.geometry = nn.Sequential(nn.Linear(bands, width), nn.GELU(), nn.Linear(width, categories))
        self.local_head = nn.Linear(width, categories)
        self.context = SpatialAttention(width, programs, bands, variant != 'universal')
        self.mean_head = nn.Linear(width * bands, categories)
        self.gene_head = nn.Parameter(torch.randn(categories, width) / math.sqrt(width))
        self.log_concentration = nn.Parameter(torch.tensor(math.log(80.)))
        self.register_buffer('log_prior', torch.zeros(categories))

    def forward(self, geometry, center, neighbors, distances, mask):
        logits = self.log_prior + self.geometry(geometry)
        if self.variant in ('local', 'joint_mean', 'joint_attention', 'universal', 'shuffled', 'shifted', 'shuffled_counts'):
            h = self.local(center)
            logits = logits + self.local_head(h)
        else:
            h = torch.zeros((len(center), self.gene_head.shape[1]), device=center.device)
        if self.variant in ('neighbors', 'joint_mean', 'joint_attention', 'universal', 'shuffled', 'shifted', 'shuffled_counts'):
            n = self.local(neighbors)
            if self.variant in ('neighbors', 'joint_mean'):
                mean = (n * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp_min(1)
                logits = logits + self.mean_head(mean.flatten(1))
            else:
                context = self.context(h, n, distances, mask)
                gene_context = torch.einsum('gp,bph->bgh', self.membership, context)
                logits = logits + torch.einsum('bgh,gh->bg', gene_context, self.gene_head)
        return logits.softmax(-1), self.log_concentration.clamp(-4, 9).exp()


def count_nll(counts, probabilities, concentration):
    """Dirichlet-multinomial negative log likelihood, including multinomial coefficient."""
    p = probabilities.clamp_min(1e-7)
    p = p / p.sum(-1, keepdim=True)
    alpha = p * concentration
    total = counts.sum(-1)
    ll = (torch.lgamma(concentration) - torch.lgamma(total + concentration)
          + (torch.lgamma(counts + alpha) - torch.lgamma(alpha)).sum(-1)
          + torch.lgamma(total + 1) - torch.lgamma(counts + 1).sum(-1))
    return -ll
