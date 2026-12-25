"""
utils/inference3d.py
--------------------
Sliding-window inference for full 3D volumes and a single entry point used by every
evaluation / inference path:

    logits = forward_logits(model, images, cfg)

  * 2D (dataset.spatial_dims = 2) -> plain  model(images)           (unchanged behaviour)
  * 3D                              -> Gaussian-weighted sliding window over `dataset.patch_size`

Config keys (dataset section, all optional):
    patch_size            [D,H,W]   window size (required for 3D)
    sw_overlap            0.5       fraction of overlap between neighbouring windows
    sw_batch_size         2         windows per forward pass
"""
import itertools
from functools import lru_cache

import numpy as np
import torch
from torch.amp import autocast


@lru_cache(maxsize=8)
def _gaussian_weight(patch_size, sigma_scale=0.125):
    axes = []
    for p in patch_size:
        x = np.arange(p) - (p - 1) / 2.0
        axes.append(np.exp(-0.5 * (x / (p * sigma_scale)) ** 2))
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    w = w / w.max()
    return torch.from_numpy(np.maximum(w, 1e-3).astype(np.float32))


def _starts(size, patch, overlap):
    if size <= patch:
        return [0]
    step = max(1, int(patch * (1.0 - overlap)))
    s = list(range(0, size - patch + 1, step))
    if s[-1] != size - patch:
        s.append(size - patch)
    return s


@torch.no_grad()
def sliding_window_predict(model, x, patch_size, overlap=0.5, sw_batch_size=2, amp=True):
    """x: [B,C,D,H,W] -> log-probabilities [B,n_classes,D,H,W] (valid input for CE / Dice / argmax)."""
    patch_size = tuple(int(p) for p in patch_size)
    B, C, *spatial = x.shape
    # pad up to at least one window
    pad, padded = [], False
    for s, p in zip(reversed(spatial), reversed(patch_size)):
        extra = max(0, p - s); pad += [extra // 2, extra - extra // 2]; padded |= extra > 0
    xp = torch.nn.functional.pad(x, pad) if padded else x
    D, H, W = xp.shape[2:]
    coords = list(itertools.product(_starts(D, patch_size[0], overlap),
                                    _starts(H, patch_size[1], overlap),
                                    _starts(W, patch_size[2], overlap)))
    wgt = _gaussian_weight(patch_size).to(x.device)

    out_prob, out_w = None, torch.zeros((D, H, W), device=x.device)
    outs = []
    for b in range(B):
        prob = None
        for i in range(0, len(coords), sw_batch_size):
            chunk = coords[i:i + sw_batch_size]
            patches = torch.stack([xp[b, :, z:z + patch_size[0], y:y + patch_size[1], u:u + patch_size[2]]
                                   for z, y, u in chunk])
            with autocast(x.device.type, enabled=amp and x.device.type == "cuda"):
                logits = model(patches)
            p = torch.softmax(logits.float(), dim=1)
            if prob is None:
                prob = torch.zeros((p.shape[1], D, H, W), device=x.device)
                out_w.zero_()
            for k, (z, y, u) in enumerate(chunk):
                sl = (slice(None), slice(z, z + patch_size[0]), slice(y, y + patch_size[1]), slice(u, u + patch_size[2]))
                prob[sl] += p[k] * wgt
                out_w[sl[1:]] += wgt
        prob = prob / out_w.clamp_min(1e-6)
        outs.append(prob[:, :spatial[0], :spatial[1], :spatial[2]] if not padded else
                    prob[:, pad[-2]:pad[-2] + spatial[0], pad[-4]:pad[-4] + spatial[1], pad[-6]:pad[-6] + spatial[2]])
    return torch.log(torch.stack(outs).clamp_min(1e-6))


def forward_logits(model, images, cfg, amp=True):
    """Dispatch: plain forward for 2D, sliding window for 3D. Caller handles autocast for 2D."""
    ds = cfg["dataset"]
    if ds.get("spatial_dims", 2) == 3:
        return sliding_window_predict(model, images, ds["patch_size"],
                                      overlap=ds.get("sw_overlap", 0.5),
                                      sw_batch_size=ds.get("sw_batch_size", 2), amp=amp)
    return model(images)
