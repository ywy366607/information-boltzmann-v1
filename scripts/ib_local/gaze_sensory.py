"""Native byte sensory encoding and lossless tensor serialization."""
from __future__ import annotations
import base64
import numpy as np
import torch
from torch.nn import functional as F


def _resolve_model_dim_and_device(engine) -> tuple[int, torch.device]:
    model = getattr(engine, 'model', None)
    body = getattr(model, 'body', None) if model is not None else None
    base = getattr(body, 'base', None) if body is not None else None
    if base is not None and hasattr(base, 'source') and hasattr(base.source, 'embedding'):
        w = base.source.embedding.weight
        return int(w.shape[1]), w.device
    enc = getattr(model, 'encoder', None) if model is not None else None
    if enc is not None and hasattr(enc, 'in_features'):
        dev = next(enc.parameters()).device
        return int(enc.in_features), dev
    dev = getattr(engine, 'device', torch.device('cpu'))
    return 64, torch.device(dev)


def _tensor_to_b64(t: torch.Tensor) -> dict:
    arr = t.detach().cpu().contiguous().numpy()
    return dict(
        dtype=str(arr.dtype),
        shape=list(arr.shape),
        b64=base64.b64encode(arr.tobytes()).decode('ascii'),
    )


def _b64_to_tensor(spec: dict, *, device: torch.device) -> torch.Tensor:
    raw = base64.b64decode(spec['b64'].encode('ascii'))
    arr = np.frombuffer(raw, dtype=np.dtype(spec['dtype'])).reshape(spec['shape']).copy()
    return torch.from_numpy(arr).to(device=device)


@torch.no_grad()
def encode_sensory_bytes(engine, raw_bytes: bytes, *, d_model: int, device: torch.device) -> torch.Tensor:
    """Encode raw UTF-8 bytes through MengLi's own byte embedding table (no extra forward pass)."""
    if not raw_bytes:
        return torch.zeros(d_model, device=device, dtype=torch.float32)
    sample = raw_bytes[:512]
    model = getattr(engine, 'model', None)
    body = getattr(model, 'body', None) if model is not None else None
    base = getattr(body, 'base', None) if body is not None else None
    if base is not None and hasattr(base, 'source') and hasattr(base.source, 'embedding'):
        w = base.source.embedding.weight
        ids = torch.as_tensor(np.frombuffer(sample, dtype=np.uint8).astype(np.int64), device=w.device)
        emb = F.embedding(ids, w).float()  # [L, d]
        mean_v = emb.mean(dim=0)
        if emb.shape[0] >= 8:
            tail_v = emb[-min(64, emb.shape[0]):].mean(dim=0)
            vec = 0.65 * mean_v + 0.35 * tail_v
        else:
            vec = mean_v
        return F.normalize(vec.to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)

    arr = np.frombuffer(sample, dtype=np.uint8)
    hist = np.bincount(arr, minlength=256).astype(np.float32)
    hist /= max(float(hist.sum()), 1.0)
    out = np.zeros(d_model, dtype=np.float32)
    for idx in range(256):
        out[idx % d_model] += hist[idx]
    t = torch.from_numpy(out).to(device=device, dtype=torch.float32)
    return F.normalize(t, dim=-1, eps=1e-6)


@torch.no_grad()
def encode_sensory_batch(engine, payloads: list[bytes], *, d_model: int, device: torch.device) -> torch.Tensor:
    """Same known-byte read as encode_sensory_bytes, without N separate GPU launches.

    Weighted byte histograms exactly implement the existing mean/tail read.
    Neither the GDN nor a per-event neural head is added.
    """
    counts = np.zeros((len(payloads), 256), dtype=np.float32)
    for i, payload in enumerate(payloads):
        raw = np.frombuffer(payload[:512], dtype=np.uint8)
        if len(raw):
            counts[i] = np.bincount(raw, minlength=256) / len(raw)
            if len(raw) >= 8:
                tail = raw[-min(64, len(raw)):]
                counts[i] = .65 * counts[i] + .35 * np.bincount(tail, minlength=256) / len(tail)
    model = getattr(engine, 'model', None)
    base = getattr(getattr(getattr(model, 'body', None), 'base', None), 'source', None)
    embedding = getattr(base, 'embedding', None)
    if embedding is not None:
        weight = embedding.weight
        vectors = torch.as_tensor(counts, device=weight.device) @ weight.float()
    else:
        # Match the non-neural numerical/interface fallback of the scalar read.
        counts = np.zeros_like(counts)
        for i, payload in enumerate(payloads):
            raw = np.frombuffer(payload[:512], dtype=np.uint8)
            if len(raw):
                counts[i] = np.bincount(raw, minlength=256) / len(raw)
        folded = np.zeros((len(payloads), d_model), dtype=np.float32)
        for j in range(256):
            folded[:, j % d_model] += counts[:, j]
        vectors = torch.as_tensor(folded, device=device)
    return F.normalize(vectors.to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)


@torch.no_grad()
def read_body_state(engine, *, d_model: int, device: torch.device) -> torch.Tensor:
    """Read MengLi's live recurrent body state vector cleanly in R^d."""
    if engine is not None and hasattr(engine, '_read_source'):
        try:
            h = engine._read_source()
            if torch.is_tensor(h) and h.numel() >= d_model:
                v = h.detach().float().reshape(-1)[:d_model].to(device)
                return F.normalize(v, dim=-1, eps=1e-6)
        except Exception:
            pass
    return torch.zeros(d_model, device=device, dtype=torch.float32)


def classify_interaction_mode(spoke: bool, send_target: str, observe_target: str) -> str:
    """Derive human-readable telemetry label purely from orthogonal `(spoke, out, in)`."""
    out_t = str(send_target or 'none')
    in_t = str(observe_target or 'none')
    if not spoke:
        if in_t == 'none':
            return 'quiet_self_evolution'
        if in_t == 'book':
            return 'quiet_reading'
        if in_t == 'mother':
            return 'look_at_mother'
        return f'observe_{in_t}'
    if out_t == 'none':
        if in_t == 'none':
            return 'inner_monologue'
        if in_t == 'book':
            return 'read_aloud_solo'
        return f'self_talk_observing_{in_t}'
    if out_t == 'book' and in_t == 'book':
        return 'book_search'
    if out_t == 'book' and in_t == 'mother':
        return 'read_aloud_to_mother'
    if out_t == 'mother' and in_t == 'mother':
        return 'face_to_face_chat'
    if out_t == 'mother' and in_t == 'book':
        return 'co_reading_talk'
    if in_t == 'none':
        return f'call_{out_t}_and_pause'
    return f'send_{out_t}_observe_{in_t}'
