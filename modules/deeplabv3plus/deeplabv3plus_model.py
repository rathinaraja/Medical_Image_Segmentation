"""
modules/deeplabv3plus/deeplabv3plus_model.py
--------------------------------------------
DeepLabv3+ (2D and 3D): atrous ResNet encoder + ASPP + light decoder.
Reference: Chen et al., ECCV 2018 (https://arxiv.org/abs/1802.02611)

    image -> ResNet (output_stride 16, last stage dilated) --> ASPP --> up x4 ─┐
                  └── layer1 (stride 4) -> 1x1 conv (48 ch) ───────────────────┴─> concat
                                                  -> 2 x (3x3 conv) -> classifier -> up to input size

Notes
  * 2D + pretrained=true loads torchvision ImageNet weights (needs internet on first use).
  * 3D trains from scratch; use a smaller `backbone_depth` (18/34) and `width` (32) to fit memory,
    and smaller atrous rates (e.g. [2, 4, 6]) because 3D feature maps are small.
  * The ASPP image-pooling branch uses GroupNorm instead of BatchNorm so that batch size 1
    (common in 3D) does not fail on a 1x1(x1) feature map.

Args:
    n_channels, n_classes
    spatial_dims   : 2 | 3
    backbone_depth : 18 | 34 | 50 | 101
    output_stride  : 8 | 16 | 32
    atrous_rates   : list of 3 dilation rates for ASPP
    aspp_channels  : channels of every ASPP branch (256)
    pretrained     : ImageNet weights for the 2D backbone
    width          : backbone stem width (64 standard)
"""
import torch
import torch.nn as nn

from modules.common.nd import Conv, BatchNorm, AdaptiveAvgPool, resize_to
from modules.common.resnet_nd import ResNetND


def _cbr(i, o, d, k=3, dil=1):
    pad = 0 if k == 1 else dil * (k // 2)
    return nn.Sequential(Conv(d)(i, o, k, padding=pad, dilation=dil, bias=False),
                         BatchNorm(d)(o), nn.ReLU(inplace=True))


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, rates, d):
        super().__init__()
        self.d = d
        self.branches = nn.ModuleList(
            [_cbr(in_ch, out_ch, d, k=1)] + [_cbr(in_ch, out_ch, d, k=3, dil=r) for r in rates])
        self.pool = nn.Sequential(AdaptiveAvgPool(d)(1), Conv(d)(in_ch, out_ch, 1, bias=False),
                                  nn.GroupNorm(min(32, out_ch), out_ch), nn.ReLU(inplace=True))
        self.project = nn.Sequential(_cbr(out_ch * (len(rates) + 2), out_ch, d, k=1), nn.Dropout(0.1))

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        outs.append(resize_to(self.pool(x), x.shape[2:], self.d))
        return self.project(torch.cat(outs, dim=1))


class DeepLabV3Plus(nn.Module):
    SUPPORTS_3D = True

    def __init__(self, n_channels: int, n_classes: int, spatial_dims: int = 2,
                 backbone_depth: int = 50, output_stride: int = 16,
                 atrous_rates=(6, 12, 18), aspp_channels: int = 256,
                 pretrained: bool = False, width: int = 64):
        super().__init__()
        d = self.spatial_dims = spatial_dims
        self.n_channels, self.n_classes = n_channels, n_classes
        self.backbone = ResNetND(backbone_depth, n_channels, d, output_stride, pretrained, width)
        low_ch, high_ch = self.backbone.out_channels[0], self.backbone.out_channels[3]

        self.aspp    = ASPP(high_ch, aspp_channels, list(atrous_rates), d)
        self.low_prj = _cbr(low_ch, 48, d, k=1)
        self.decoder = nn.Sequential(_cbr(aspp_channels + 48, 256, d), _cbr(256, 256, d))
        self.cls     = Conv(d)(256, n_classes, 1)

    def forward(self, x):
        size = x.shape[2:]
        f    = self.backbone(x)
        high = self.aspp(f["c5"])
        low  = self.low_prj(f["c2"])
        high = resize_to(high, low.shape[2:], self.spatial_dims)
        out  = self.cls(self.decoder(torch.cat([low, high], dim=1)))
        return resize_to(out, size, self.spatial_dims)
