"""
modules/common/nd.py
--------------------
Dimension-agnostic helpers (2D / 3D) shared by the N-D capable models.

    from modules.common.nd import Conv, BatchNorm, MaxPool, ConvTranspose, interp_mode

    Conv(3)(in_ch, out_ch, 3, padding=1)   # -> nn.Conv3d
    Conv(2)(in_ch, out_ch, 3, padding=1)   # -> nn.Conv2d
"""
import torch.nn as nn
import torch.nn.functional as F

_CONV   = {2: nn.Conv2d,          3: nn.Conv3d}
_BN     = {2: nn.BatchNorm2d,     3: nn.BatchNorm3d}
_POOL   = {2: nn.MaxPool2d,       3: nn.MaxPool3d}
_CT     = {2: nn.ConvTranspose2d, 3: nn.ConvTranspose3d}
_AVG    = {2: nn.AdaptiveAvgPool2d, 3: nn.AdaptiveAvgPool3d}


def _check(d):
    if d not in (2, 3):
        raise ValueError(f"spatial_dims must be 2 or 3, got {d}")
    return d

def Conv(d):          return _CONV[_check(d)]
def BatchNorm(d):     return _BN[_check(d)]
def MaxPool(d):       return _POOL[_check(d)]
def ConvTranspose(d): return _CT[_check(d)]
def AdaptiveAvgPool(d): return _AVG[_check(d)]

def interp_mode(d):
    """Linear interpolation mode for the given dimensionality."""
    return "bilinear" if _check(d) == 2 else "trilinear"

def resize_to(x, size, d):
    """Linear-resize x to spatial `size` (works for 2D and 3D)."""
    if tuple(x.shape[2:]) == tuple(size):
        return x
    return F.interpolate(x, size=tuple(size), mode=interp_mode(d), align_corners=False)

def pad_to(x, ref):
    """Zero-pad x (bottom/right of every spatial axis) so it matches ref's spatial size."""
    diff = [r - s for r, s in zip(ref.shape[2:], x.shape[2:])]
    if not any(diff):
        return x
    pad = []
    for dd in reversed(diff):          # F.pad expects last axis first
        pad += [dd // 2, dd - dd // 2]
    return F.pad(x, pad)
