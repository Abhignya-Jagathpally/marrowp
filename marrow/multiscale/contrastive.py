import torch
from torch import nn
from torch.nn import functional as F


class ScaleEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, scales):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.scale = nn.Parameter(torch.zeros(1, scales, hidden_dim))

    def forward(self, x):
        return self.project(x) + self.scale


class PairedAlignment(nn.Module):
    """CLIP-style image/RNA alignment, not natural-language CLIP."""
    def __init__(self, image_dim, molecular_dim, hidden_dim, scales, temperature=0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError('Positive temperature required')
        self.image = ScaleEncoder(image_dim, hidden_dim, scales)
        self.molecular = ScaleEncoder(molecular_dim, hidden_dim, scales)
        self.temperature = temperature

    def forward(self, image, molecular, patient):
        if image.shape[:2] != molecular.shape[:2] or patient.shape != (len(image),):
            raise ValueError('Paired batches must share row and scale axes')
        z = F.normalize(self.image(image),dim=-1).transpose(0,1)
        q = F.normalize(self.molecular(molecular),dim=-1).transpose(0,1)
        logits = (z @ q.transpose(-2,-1)) / self.temperature
        diagonal = torch.eye(len(patient),device=patient.device,dtype=torch.bool)
        permitted = (patient[:,None] != patient[None,:]) | diagonal
        if not (permitted.sum(1)>1).all():
            raise ValueError('Every contrastive query needs cross-patient negatives')
        logits = logits.masked_fill(~permitted, -torch.inf)
        target = torch.arange(len(patient),device=patient.device).repeat(logits.shape[0])
        return (F.cross_entropy(logits.flatten(0,1),target) + F.cross_entropy(logits.transpose(-2,-1).flatten(0,1),target))/2

    def context(self, image):
        return self.image(image).flatten(1)
