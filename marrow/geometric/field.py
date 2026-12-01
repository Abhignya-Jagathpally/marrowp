"""Conditional average velocity on a finite sampled-anchor graph."""
import torch
from torch import nn


class FieldVelocity(nn.Module):
    def __init__(self, latent_dim, condition_dim, hidden):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(nn.Linear(3*latent_dim+condition_dim+2,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,latent_dim))

    def forward(self, z, r, t, condition, graph):
        neighbor = graph.apply(z)
        time = torch.cat((r,t),dim=-1).expand(z.shape[0],z.shape[1],2)
        return self.net(torch.cat((z,neighbor,z-neighbor,condition,time),dim=-1))

    def loss(self, target, condition, graph, rho, flow=False, noise=None, times=None):
        eps = torch.randn_like(target) if noise is None else noise
        eps = graph.noise(eps,rho)
        if times is None:
            t = torch.rand_like(target[:,:1,:1]); r = t if flow else torch.rand_like(t)*t
            if not flow:
                r = torch.where(torch.rand_like(t)<0.25,t,r)
        else:
            r,t=times
        if (r<0).any() or (r>t).any() or (t>1).any():
            raise ValueError('Invalid flow times')
        v=eps-target; z=(1-t)*target+t*eps
        if flow:
            return (self(z,t,t,condition,graph)-v).square().mean()
        u,du=torch.func.jvp(lambda z,r,t:self(z,r,t,condition,graph),(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
        return (u-(v-(t-r)*du).detach()).square().mean()

    @torch.no_grad()
    def sample(self, condition, graph, rho, draws, generator, steps=1):
        c=condition.expand(draws,-1,-1)
        z=graph.noise(torch.randn((draws,c.shape[1],self.latent_dim),device=c.device,generator=generator),rho)
        for step in range(steps,0,-1):
            t=torch.full_like(z[:,:1,:1],step/steps)
            r=torch.zeros_like(t) if steps==1 else t
            z=z-self(z,r,t,c,graph)/steps
        return z


class GaussianField(nn.Module):
    """Matched marginal Gaussian comparator with the same fixed graph-noise prior."""
    def __init__(self, latent_dim, condition_dim, hidden):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(condition_dim,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,2*latent_dim))

    def parameters_at(self,c):
        mean,ls=self.net(c).chunk(2,-1)
        return mean,ls.clamp(-4,3)

    def loss(self,target,condition,graph,rho,flow=False):
        mean,ls=self.parameters_at(condition)
        return (ls+.5*((target-mean)*(-ls).exp()).square()).mean()

    @torch.no_grad()
    def sample(self,condition,graph,rho,draws,generator,steps=1):
        mean,ls=self.parameters_at(condition)
        eps=torch.randn((draws,*mean.shape[1:]),device=mean.device,generator=generator)
        return mean+ls.exp()*graph.noise(eps,rho)


class CountField(nn.Module):
    """Depth-normalized multinomial cross-entropy; deterministic mass comparator."""
    def __init__(self,latent_dim,condition_dim,hidden):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(condition_dim,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,18))

    def loss(self,target,condition,graph,rho,flow=False):
        return -(target*self.net(condition).log_softmax(-1)).sum(-1).mean()

    @torch.no_grad()
    def sample(self,condition,graph,rho,draws,generator,steps=1):
        return self.net(condition).softmax(-1).reshape(1,condition.shape[1],3,6).expand(draws,-1,-1,-1)
