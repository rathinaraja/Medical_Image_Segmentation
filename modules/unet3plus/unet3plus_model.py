"""
modules/unet3plus/unet3plus_model.py
------------------------------------
UNet 3+ : full-scale skip connections (2D and 3D).
Reference: Huang et al., ICASSP 2020 (https://arxiv.org/abs/2004.08790)

Every decoder stage X_De^i fuses feature maps of *all* five scales:
    * smaller-scale encoder maps  X_En^j (j < i) -> max-pooled by 2^(i-j)
    * same-scale encoder map      X_En^i         -> conv
    * larger-scale decoder maps   X_De^j (j > i) -> up-sampled by 2^(j-i)   (bottom: X_En^5)
Each source is reduced to `cat_channels` (64) with a 3x3 conv-BN-ReLU, the five maps are
concatenated (5 * cat_channels) and fused by another 3x3 conv-BN-ReLU.

Not included: deep supervision and the classification-guided module (CGM) of the paper.

Args:
    n_channels   : input channels
    n_classes    : output classes
    spatial_dims : 2 or 3
    base_filters : width of the first encoder stage (64 = paper; use 16-32 for 3D)
    cat_channels : channels each skip source is reduced to (default = base_filters)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.common.nd import Conv, BatchNorm, MaxPool, resize_to
from modules.unet.unet_parts import DoubleConv


def _cbr(i, o, d):
    return nn.Sequential(Conv(d)(i, o, 3, padding=1, bias=False), BatchNorm(d)(o), nn.ReLU(inplace=True))


class UNet3Plus(nn.Module):
    SUPPORTS_3D = True

    def __init__(self, n_channels: int, n_classes: int, spatial_dims: int = 2,
                 base_filters: int = 64, cat_channels: int = None):
        super().__init__()
        d = self.spatial_dims = spatial_dims
        self.n_channels, self.n_classes = n_channels, n_classes
        f   = base_filters
        cat = cat_channels or base_filters
        ch  = [f, f * 2, f * 4, f * 8, f * 16]
        self.cat = cat
        L = 5

        # ── Encoder ───────────────────────────────────────────────────────
        self.enc = nn.ModuleList([DoubleConv(n_channels, ch[0], spatial_dims=d)] +
                                 [DoubleConv(ch[i - 1], ch[i], spatial_dims=d) for i in range(1, L)])
        self.pool = MaxPool(d)(2)

        # ── Decoder (stages 3,2,1,0; stage 4 is the encoder bottleneck) ───
        # branches[s][j] : reduces source j to `cat` channels for decoder stage s
        self.branches = nn.ModuleDict()
        self.fuse     = nn.ModuleList()
        for s in range(L - 2, -1, -1):
            for j in range(L):
                src_ch = ch[j] if j <= s else (ch[L - 1] if j == L - 1 else cat * L)   # decoder outputs have cat*L channels
                self.branches[f"{s}_{j}"] = _cbr(src_ch, cat, d)
            self.fuse.append(_cbr(cat * L, cat * L, d))
        self.outc = Conv(d)(cat * L, n_classes, kernel_size=1)

    def _pool_to(self, x, k):
        for _ in range(k):
            x = self.pool(x) if min(x.shape[2:]) > 1 else x
        return x

    def forward(self, x):
        L = 5
        e = []
        h = x
        for i, blk in enumerate(self.enc):
            h = blk(h if i == 0 else self.pool(h))
            e.append(h)

        dec = {L - 1: e[L - 1]}                    # bottleneck
        for idx, s in enumerate(range(L - 2, -1, -1)):
            ref  = e[s]
            outs = []
            for j in range(L):
                if j < s:      src = self._pool_to(e[j], s - j)            # finer encoder -> pool
                elif j == s:   src = e[s]
                else:          src = dec[j]                                 # coarser (encoder bottleneck or decoder)
                src = self.branches[f"{s}_{j}"](src)
                outs.append(resize_to(src, ref.shape[2:], self.spatial_dims))
            dec[s] = self.fuse[idx](torch.cat(outs, dim=1))
        return self.outc(dec[0])
