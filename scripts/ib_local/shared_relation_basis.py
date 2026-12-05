"""Shared role coordinates learned through real relation predictions.

Schema 1 reconstructs the historical four/five-coordinate body. Schema 2
retains all encoded role coordinates with a learned positive diagonal metric.
Both use the existing finite quadratic revision and common operator draws.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SharedRelationBasis(nn.Module):
    schema = 1
    def __init__(self, latent, *, device=None, dtype=None):
        super().__init__()
        kw=dict(device=device,dtype=dtype)
        self.condition=nn.Linear(latent,1,**kw)
        self.action=nn.Linear(latent,2,bias=False,**kw)
        self.gate=nn.Linear(latent,2,**kw)
        self.mother=nn.Linear(latent,1,bias=False,**kw)
        self.log_noise=nn.Parameter(torch.zeros(3,latent,**kw))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, source, action, mother=None, *, modulated=False):
        del modulated
        if not torch.is_grad_enabled():
            from scripts.ib_local.preview_runtime import _scope, tensor_key
            active = _scope.get()
            if active is not None and getattr(active[0], 'relation_basis', None) is self:
                cache = active[1]
                key = ('shared_relation_basis_cg', tensor_key(self.condition.weight),
                       tensor_key(self.gate.weight))
                entry = cache.get(key)
                if entry is None:
                    cg_w = torch.cat((self.condition.weight, self.gate.weight), 0)
                    cg_b = torch.cat((self.condition.bias, self.gate.bias), 0)
                    cache[key] = ((cg_w, cg_b), (self.condition.weight, self.gate.weight))
                else:
                    cg_w, cg_b = entry[0]
                cg = F.linear(source, cg_w, cg_b)
                c = cg[..., :1].tanh()
                u = self.action(action-source).tanh()*(2*cg[..., 1:].sigmoid())
                if mother is None:
                    return torch.cat((torch.ones_like(c), c, u), -1)
                return torch.cat((torch.ones_like(c), c, u, self.mother(mother-source).tanh()), -1)
        c=self.condition(source).tanh()
        u=self.action(action-source).tanh()*(2*self.gate(source).sigmoid())
        values=[torch.ones_like(c),c,u]
        if mother is not None:
            values.append(self.mother(mother-source).tanh())
        return torch.cat(values,-1)

    def noise(self, *, mother=False, transport=False):
        index=2 if transport else (0 if mother else 1)
        if not torch.is_grad_enabled():
            from scripts.ib_local.preview_runtime import _scope, tensor_key
            active = _scope.get()
            if active is not None and getattr(active[0], 'relation_basis', None) is self:
                cache = active[1]
                key = ('shared_relation_basis_noise', index, tensor_key(self.log_noise))
                entry = cache.get(key)
                if entry is not None:
                    return entry[0]
                out = F.softplus(self.log_noise[index])+torch.finfo(self.log_noise.dtype).eps
                if bool((out > 0).all()):
                    out._verified_positive = True
                cache[key] = (out, (self.log_noise,))
                return out
        return F.softplus(self.log_noise[index])+torch.finfo(self.log_noise.dtype).eps

    @staticmethod
    @torch.no_grad()
    def _pca(layer, observations, *, center):
        mean=observations.mean(0)
        centered=observations-mean
        covariance=centered.T@centered/max(len(observations)-1,1)
        eigenvalue,eigenvector=torch.linalg.eigh(covariance.double())
        count=layer.out_features
        directions=eigenvector[:,-count:].T.flip(0).to(observations)
        scale=eigenvalue[-count:].flip(0).to(observations).clamp_min(
            torch.finfo(observations.dtype).eps).sqrt()
        layer.weight.copy_(directions/scale[:,None])
        if layer.bias is not None:
            layer.bias.copy_(-layer.weight@mean if center else torch.zeros_like(layer.bias))

    @torch.no_grad()
    def initialize(self, model):
        m,enc=model.memory,model.encoder
        valid=m.occupied & (m.count==1) & m.mother_valid & (m.mother_stamp==m.last_write)
        slots=torch.nonzero(valid).flatten()
        if len(slots)<8:
            raise ValueError('eight actual labelled facts required for shared-coordinate migration')
        s,a,y=enc(m.source[slots]),enc(m.action[slots]),enc(m.mother_next[slots])
        self._pca(self.condition,s,center=True)
        self._pca(self.action,a-s,center=False)
        self._pca(self.mother,y-s,center=False)
        base=model.long_predictor(torch.cat((s,a),-1))
        mother_base=base+model.mother_from_boundary(base)
        noise=[(y-mother_base).square().mean(0)]
        decision=m.internal_valid[slots] & (m.internal_stamp[slots]==m.last_write[slots])
        if not bool(decision.any()):
            raise ValueError('actual completed decision facts required for transport scale')
        end=enc(m.internal_next[slots[decision]])
        noise.extend(((end-base[decision]).square().mean(0),
                      (end-y[decision]).square().mean(0)))
        value=torch.stack(noise).clamp_min(torch.finfo(s.dtype).eps)
        # Stable inverse softplus: log(expm1(v)) = v+log(1-exp(-v)).
        self.log_noise.copy_(value+torch.log(-torch.expm1(-value)))
        return dict(facts=len(slots),decision_facts=int(decision.sum()),
                    initial_noise=value.mean(-1).tolist())


class NativeRelationBasis(SharedRelationBasis):
    """Diagonal metric on the existing latent role vectors, without a bottleneck.

    This is an explicit finite feature map for the SAME quadratic revision,
    not the exponential-cosine GP used by the offline kernel benchmark.
    Positive diagonal weights retain both direction and magnitude. The shared
    operator draws therefore remain valid across actions and revisions.
    """
    schema = 2

    def __init__(self, latent, *, device=None, dtype=None):
        nn.Module.__init__(self)
        kw = dict(device=device, dtype=dtype)
        self.log_relevance = nn.Parameter(torch.zeros(3, latent, **kw))
        self.log_noise = nn.Parameter(torch.zeros(3, latent, **kw))
        self.register_buffer('center', torch.zeros(latent, **kw))
        self.register_buffer('scale', torch.ones(3, **kw))

    def forward(self, source, action, mother=None, *, modulated=False):
        # A null action remains exactly zero. No normalization discards the
        # magnitude of an action difference; centering only translates context.
        vectors = [source - self.center, action - source]
        if mother is not None:
            vectors.append(mother - source)
        relevance = F.softplus(self.log_relevance[:len(vectors)])
        relevance = relevance + torch.finfo(relevance.dtype).eps
        precision = (relevance / source.shape[-1]).sqrt()
        scaled = [v / self.scale[i] * precision[i] for i, v in enumerate(vectors)]
        if modulated and mother is None:
            z_s = (vectors[0] / self.scale[0]) * relevance[0].sqrt()
            scaled.append(torch.tanh(z_s) * scaled[1])
        return torch.cat(scaled, -1)

    @torch.no_grad()
    def initialize(self, model):
        m, enc = model.memory, model.encoder
        valid = m.occupied & (m.count == 1) & m.mother_valid & (m.mother_stamp == m.last_write)
        slots = torch.nonzero(valid).flatten()
        if len(slots) < 2:
            raise ValueError('native metric initialization requires actual varied historical evidence')
        s, a, y = enc(m.source[slots]), enc(m.action[slots]), enc(m.mother_next[slots])
        self.center.copy_(s.mean(0))
        rms = torch.stack([(s-self.center).square().mean().sqrt(),
                           (a-s).square().mean().sqrt(), (y-s).square().mean().sqrt()])
        if not bool(torch.isfinite(rms).all()):
            raise ValueError('nonfinite native role coordinates')
        self.scale.copy_(torch.where(rms > 0, rms, torch.ones_like(rms)))
        return dict(facts=len(slots), role_width=enc.out_features,
                    feature_widths=[2*enc.out_features, 3*enc.out_features],
                    role_rms=rms.tolist(), covariance='positive diagonal; action magnitudes retained')


def configure_shared_relation_basis(engine, *, initialize=False, schema=1):
    if not hasattr(engine.model,'causal_relations'):
        raise ValueError('requires the inherited complete causal-program body')
    if schema not in (1, 2):
        raise ValueError('unknown relation coordinate schema')
    if hasattr(engine.model,'relation_basis'):
        if getattr(engine.model.relation_basis, 'schema', 1) != schema:
            raise ValueError('use explicit settled-boundary adoption to change relation coordinates')
        return None
    w=engine.model.encoder.weight
    # Initialization never consumes the continuing individual's sample RNG.
    with torch.random.fork_rng(devices=[w.device] if w.is_cuda else []):
        cls = SharedRelationBasis if schema == 1 else NativeRelationBasis
        module=cls(w.shape[0],device=w.device,dtype=w.dtype)
    receipt=module.initialize(engine.model) if initialize else None
    engine.model.relation_basis=module
    engine.optimizer.add_param_group(dict(params=list(module.parameters()),
        lr=engine.optimizer.param_groups[0]['lr']))
    engine.params=[p for p in engine.model.parameters() if p.requires_grad]
    engine.groups=(*engine.groups[:2],[p for n,p in engine.model.named_parameters()
                                     if not n.startswith('body.')])
    engine.shared_relation_basis_schema=schema
    return receipt
