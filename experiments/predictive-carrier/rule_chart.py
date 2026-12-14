"""Compile one stored gated residual law to its semantic coordinates.

The chart consumes one native feature prefix psi. It is not yet a GDN
recurrence or an archive replacement. Outputs retain the native slot
coordinates as well as the residual, so this compilation does not discard
those readouts. Parent provenance/eligibility is a typed caller input.
"""
from dataclasses import dataclass
import torch


@dataclass
class RuleChart:
    mu: torch.Tensor
    read_probes: torch.Tensor
    theta: torch.Tensor
    bias: torch.Tensor
    decode: torch.Tensor
    offset: torch.Tensor
    max_r2: float
    min_cos: float
    use_cosine: bool
    rank: int
    cut_offsets: torch.Tensor

    @classmethod
    def compile(cls, rec, *, dtype=torch.float64):
        def t(key): return torch.tensor(rec[key], dtype=dtype)
        mu, u = t('mu_in'), t('u_in')
        normals=[]; offsets=[]
        for cut in rec.get('scope_cuts',()):
            n=torch.tensor(cut['normal'],dtype=dtype)
            c=torch.tensor(cut['center'],dtype=dtype)
            normals.append(torch.nn.functional.pad(n,(0,len(mu)-len(n))))
            offsets.append((c[:len(n)]*n).sum())
        probes=torch.cat([mu[:,None],u]+([torch.stack(normals,dim=-1)] if normals else []),dim=-1)
        min_cos=float(rec.get('min_cos',-1.))
        return cls(mu,probes,t('theta'),t('b_out'),t('v_out'),mu@u,
                   max(1.,float(rec.get('max_radius_sq',4.))*4.),min_cos,
                   min_cos>-.99 and float(mu.norm())>1e-6,u.shape[-1],
                   torch.stack(offsets) if offsets else mu.new_empty((0,)))

    @property
    def width(self):return self.read_probes.shape[-1]+1

    def encode(self,psi):
        x=psi[...,:len(self.mu)].to(self.mu)
        return torch.cat((x.square().sum(-1,keepdim=True),x@self.read_probes),dim=-1)

    def read(self,z,parents_ok=True):
        norm_sq, mean_product=z[...,0],z[...,1]
        distance=norm_sq-2*mean_product+self.mu.square().sum()
        scope=distance<=self.max_r2
        if self.use_cosine:
            denom=norm_sq.clamp_min(0).sqrt().clamp_min(1e-8)*self.mu.norm().clamp_min(1e-8)
            scope=scope & (mean_product/denom>=self.min_cos)
        if self.cut_offsets.numel():
            scope=scope & ((z[...,2+self.rank:]-self.cut_offsets)>0).all(-1)
        scope=scope & torch.as_tensor(parents_ok,device=scope.device)
        coords=(z[...,2:2+self.rank]-self.offset)@self.theta+self.bias
        coords=torch.where(scope[...,None],coords,0.)
        return scope, coords, coords@self.decode.T


def new_direction_relative_residue(old, normal):
    """Nonzero residue refutes deriving a new normal via old linear probes."""
    n=normal.to(old.read_probes)
    u,s,_=torch.linalg.svd(old.read_probes,full_matrices=False)
    q=u[:,s>1e-10*s.max()]
    rem=n-q@(q.T@n)
    return float(rem.norm()/n.norm())
