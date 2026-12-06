"""Class tokens: a differentiable path through the frozen HumanSL net with the metadata encoder bypassed.

HumanSL's metadata enters the net only as x_meta = MetadataEncoder(row), a (b, 384) vector added as a
per-channel bias at the trunk input (KataGo model_pytorch.py Model.forward). Here x_meta is supplied
directly (a class token), gradients flow to it and the weights stay frozen.

Bypass mechanism: Model.forward calls `self.metadata_encoder.forward(input_meta, extra_outputs)`
directly, not through `__call__`, so a forward hook on the encoder would never fire. Instead the
encoder's `forward` is shadowed by an instance attribute for the duration of one call and the previous
one restored afterwards, so HumanSL.log_policy / move_logp keep their behaviour. The shadow passes
`input_meta` (which is x) through, cast to the dtype the encoder's own output has in that context (the
autocast dtype when autocast is on), so the trunk runs exactly as on HumanSL's path; the cast is
differentiable and the gradient reaches the fp32 x. One thread at a time per net: a second thread entering
the bypass on the same net raises RuntimeError (the same thread may nest).

AMP gradients: under fp16 autocast the gradient to x passes through fp16 conv backward. Per-element
gradients inside the trunk are tiny (|d logp / dx| is ~1e-3 per position, then divided by the batch size
for a mean loss and spread over 361 points and 384 channels) and underflow fp16 (subnormal floor 6e-8).
Training under AMP must therefore
  - reduce the loss by **sum** over positions (or mean times a known constant), not a plain mean, and
  - backpropagate with `scaled_backward(loss, params, scale)` (a fixed loss scale, default 1024, which
    unscales the gradient in fp32 and skips a step whose gradient is not finite), or an equivalent
    torch.amp.GradScaler recipe.
`scripts/token_bench.py --check` measures the AMP gradient's cosine to the fp32 gradient for this recipe.

Perf note: `legal` and `moves` are round-tripped through numpy (legal check and mask) on every call; a
training loop that keeps them on the device pays a small D2H/H2D copy per step.
"""
import contextlib
import math
import threading

import numpy as np

from aicup import humansl

LADDER_POS = [16.0, 14.5, 13.0, 12.0, 11.0, 10.5, 10.0, 9.6, 9.2, 8.8]   # D..6D, humansl._RANKS index
_RANK_OF = {v: k for k, v in humansl._RANKS.items()}


def _freeze(model):
    if not getattr(model, '_tokens_frozen', False):
        for p in model.net.parameters():
            p.requires_grad_(False)
        model._tokens_frozen = True


def encode(model, rows):
    """Metadata-encoder output (n, 384) float32 on model.device for (n, 192) profile rows."""
    import torch
    _freeze(model)
    with torch.no_grad():
        r = torch.as_tensor(np.asarray(rows, np.float32), device=model.device)
        return model.net.metadata_encoder(r, None).float()


_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _autocast_dtype(device_type):
    import torch
    return torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None


def _shadow_forward(input_meta, extra_outputs):
    """The encoder output replaced by input_meta (= x), in the dtype the encoder's last Linear would give."""
    dt = _autocast_dtype(input_meta.device.type)
    return input_meta if dt is None else input_meta.to(dt)


@contextlib.contextmanager
def _bypass(net):
    """Inside, net(..., input_meta=x) uses x as the metadata-encoder output. Restores whatever forward
    the encoder had before (nesting is safe); a second thread on the same net raises RuntimeError."""
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(id(net), threading.RLock())
    if not lock.acquire(blocking=False):
        raise RuntimeError('tokens._bypass: the net is in use by another thread')
    enc = net.metadata_encoder
    missing = object()
    prev = enc.__dict__.get('forward', missing)
    enc.forward = _shadow_forward
    try:
        yield
    finally:
        if prev is missing:
            del enc.forward
        else:
            enc.forward = prev
        lock.release()


def _np(a):
    return a.detach().cpu().numpy() if hasattr(a, 'detach') else np.asarray(a)


def scaled_backward(loss, params, scale=1024.0):
    """loss.backward() with a fixed loss scale, for AMP: grads of (loss * scale) w.r.t. params (a tensor
    or a list), unscaled in fp32 and added to .grad. Returns False and leaves .grad untouched when any
    gradient is not finite (skip the optimizer step then)."""
    import torch
    params = [params] if torch.is_tensor(params) else list(params)
    grads = torch.autograd.grad(loss * scale, params, allow_unused=True)
    grads = [None if g is None else g.float() / scale for g in grads]
    if not all(g is None or torch.isfinite(g).all() for g in grads):
        return False
    for p, g in zip(params, grads):
        if g is not None:
            p.grad = g.to(p.dtype) if p.grad is None else p.grad + g.to(p.dtype)
    return True


def logp_played(model, bin, glob, x, moves, amp=True, legal=None, chunk=1024):
    """log p(moves[i] | position i) (b,) float32 with x (b, 384) in place of the encoder output.
    bin (b, 22, 19, 19), glob (b, 19) numpy or tensors; moves (b,) 0..361. Masking as in
    HumanSL.log_policy (`legal` is legal_mask(bin), computed when not given); raises ValueError, as
    move_logp does, when a played move is illegal. amp: fp16 autocast on CUDA; ignored on CPU. Grad mode
    is whatever the caller has. The net runs `chunk` positions at a time (with grad on, every chunk's
    graph is kept until backward, so chunking bounds memory only under no_grad)."""
    import torch
    _freeze(model)
    dev = model.device
    legal = humansl.legal_mask(_np(bin)) if legal is None else _np(legal)
    mv_np = _np(moves).astype(np.int64)
    if not legal[np.arange(len(mv_np)), mv_np].all():
        raise ValueError('a played move is illegal in its position')
    bin_t = torch.as_tensor(bin, device=dev)
    glob_t = torch.as_tensor(glob, device=dev)
    mv = torch.as_tensor(mv_np, device=dev)
    illegal = torch.from_numpy(~legal).to(dev)
    x = x.to(dev)
    parts = []
    for s in range(0, len(mv_np), chunk):
        e = s + chunk
        with _bypass(model.net):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp and str(dev).startswith('cuda')):
                out = model.net(bin_t[s:e].float(), glob_t[s:e].float(), input_meta=x[s:e])
        logits = out[0][0][:, 0].float().masked_fill(illegal[s:e], -torch.inf)
        parts.append(torch.log_softmax(logits, dim=1).gather(1, mv[s:e, None])[:, 0])
    return torch.cat(parts) if len(parts) != 1 else parts[0]


def ladder_plan():
    """For each class (D..6D): (lo, hi, w), integer rank indices with LADDER_POS = lo + w * (hi - lo)."""
    out = []
    for p in LADDER_POS:
        lo = math.floor(p)
        out.append((lo, lo + 1, p - lo))
    return out


def ladder_init(model):
    """(10, 384) float32 initial tokens: linear interpolation in x space between the encodings of the
    same-rank 'rank' profiles of the integer ranks around each LADDER_POS. Same-rank rows do not depend
    on the side to move, so one token serves both colours."""
    plan = ladder_plan()
    idx = sorted({i for lo, hi, _ in plan for i in (lo, hi)})
    rows = np.stack([humansl.profile_row('rank', _RANK_OF[i], _RANK_OF[i], True) for i in idx])
    enc = dict(zip(idx, encode(model, rows).cpu().numpy()))
    return np.stack([(1 - w) * enc[lo] + w * enc[hi] for lo, hi, w in plan]).astype(np.float32)
