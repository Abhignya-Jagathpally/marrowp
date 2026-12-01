import torch
from torch import nn


class ProgramSimplex:
    """Five disjoint transcript fractions plus the unassigned remainder."""
    def __init__(self, epsilon=1e-5):
        if epsilon <= 0:
            raise ValueError('Positive smoothing constant required')
        self.epsilon = epsilon

    def encode(self, score):
        p = torch.expm1(score) / 10000
        remaining = 1 - p.sum(-1,keepdim=True)
        if not torch.isfinite(p).all() or (p<0).any() or (remaining < -1e-6).any():
            raise ValueError('Invalid measured transcript fractions')
        return torch.log(p+self.epsilon) - torch.log(remaining.clamp_min(0)+self.epsilon)

    def decode(self, latent):
        p = torch.cat((latent,torch.zeros_like(latent[...,:1])),dim=-1).softmax(-1)[...,:-1]
        # Invert the additive smoothing transform where feasible, then project to valid fractions.
        p = (p*(1+(latent.shape[-1]+1)*self.epsilon)-self.epsilon).clamp_min(0)
        p = p / p.sum(-1,keepdim=True).clamp_min(1)
        return torch.log1p(10000*p)


class MeanVelocity(nn.Module):
    def __init__(self, output_dim, condition_dim, hidden_dim):
        super().__init__()
        self.output_dim = output_dim
        self.net = nn.Sequential(nn.Linear(output_dim+condition_dim+2,hidden_dim),nn.SiLU(),nn.Linear(hidden_dim,hidden_dim),nn.SiLU(),nn.Linear(hidden_dim,output_dim))

    def forward(self, z, r, t, condition):
        return self.net(torch.cat((z,r,t,condition),dim=-1))

    def loss(self, data, condition, noise=None, times=None):
        """MeanFlow identity with stop-gradient target; data at t=0, noise at t=1."""
        noise = torch.randn_like(data) if noise is None else noise
        if times is None:
            t = torch.rand_like(data[:,:1]); r = torch.rand_like(t)*t
            r = torch.where(torch.rand_like(t)<0.25,t,r)
        else:
            r,t = times
        if noise.shape != data.shape or (r<0).any() or (t>1).any() or (r>t).any():
            raise ValueError('Invalid flow path')
        velocity = noise-data
        z = (1-t)*data+t*noise
        u, du = torch.func.jvp(lambda z,r,t:self(z,r,t,condition), (z,r,t), (velocity,torch.zeros_like(r),torch.ones_like(t)))
        target = (velocity-(t-r)*du).detach()
        return (u-target).square().mean()

    @torch.no_grad()
    def sample(self, condition, draws, generator=None):
        c = condition.repeat(draws,1)
        z = torch.randn((len(c),self.output_dim),device=c.device,dtype=c.dtype,generator=generator)
        t = torch.ones_like(z[:,:1]); r = torch.zeros_like(t)
        return (z-self(z,r,t,c)).reshape(draws,len(condition),self.output_dim)
