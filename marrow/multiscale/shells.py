"""Nested compositional state: exclusive shells share one normalized molecular mass."""
import torch


class ShellSimplex:
    """18 categories: three disjoint spatial shells x six transcript categories.

    Smooth observed mass for ALR training. Invert smoothing and project to the simplex; no observed
    depth is supplied at inference. Coherence is within anchor, not across anchors.
    """
    def __init__(self,epsilon=1e-6): self.epsilon=epsilon

    @staticmethod
    def partition(counts):
        if counts.shape[-2:]!=(3,6) or (counts<0).any() or (counts.sum(-1)<=0).any(): raise ValueError('Invalid cumulative counts')
        shell=torch.cat((counts[...,:1,:],counts[...,1:,:]-counts[...,:-1,:]),dim=-2)
        if (shell<0).any():raise ValueError('Non-nested cumulative counts')
        return shell

    def encode(self,counts):
        shell=self.partition(counts).flatten(-2).float();mass=shell/shell.sum(-1,keepdim=True)
        log=torch.log(mass+self.epsilon)
        return log[...,:-1]-log[...,-1:]

    def mass(self,latent):
        if latent.shape[-1]!=17:raise ValueError('Expected 17 ALR coordinates')
        q=torch.cat((latent,torch.zeros_like(latent[...,:1])),dim=-1).softmax(-1)
        mass=(q*(1+18*self.epsilon)-self.epsilon).clamp_min(0).reshape(*latent.shape[:-1],3,6)
        # Rare generated vectors can project an entire center shell to zero.
        # Keep center support positive with unassigned mass, never invent target counts.
        center=mass[...,:1,:]; missing=center.sum(-1,keepdim=True)==0
        extra=torch.zeros_like(center);extra[...,-1]=self.epsilon
        mass=torch.cat((center+missing*extra,mass[...,1:,:]),dim=-2)
        return mass/mass.sum((-1,-2),keepdim=True)

    @staticmethod
    def scores(mass):
        cumulative=mass.cumsum(-2);denom=cumulative.sum(-1,keepdim=True)
        return torch.log1p(1e4*cumulative[...,:5]/denom.clamp_min(torch.finfo(mass.dtype).tiny))

    def decode(self,latent):return self.scores(self.mass(latent))
