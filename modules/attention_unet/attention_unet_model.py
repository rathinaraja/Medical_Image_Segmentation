"""
modules/attention_unet/attention_unet_model.py
-----------------------------------------------
Attention U-Net: standard UNet with attention gates on all skip connections.
Reference: Oktay et al. 2018 (https://arxiv.org/abs/1804.03999)

Architecture:
    Encoder path  →  identical to UNet
    Skip connections  →  each filtered by AttentionGate
    Decoder path  →  upsampling + attended skip + DoubleConv

    x1 = inc(input)        [B, 64,   H,    W   ]
    x2 = down1(x1)         [B, 128,  H/2,  W/2 ]
    x3 = down2(x2)         [B, 256,  H/4,  W/4 ]
    x4 = down3(x3)         [B, 512,  H/8,  W/8 ]
    x5 = down4(x4)         [B, 1024, H/16, W/16]

    up1(x5, x4→attn) → [B, 512,  H/8,  W/8 ]
    up2(  , x3→attn) → [B, 256,  H/4,  W/4 ]
    up3(  , x2→attn) → [B, 128,  H/2,  W/2 ]
    up4(  , x1→attn) → [B, 64,   H,    W   ]
    outc             → [B, n_classes, H, W  ]
"""

import torch.nn as nn
from modules.common.nd import Conv
from modules.attention_unet.attention_unet_parts import (
    DoubleConv, Down, UpAttention
)


class AttentionUNet(nn.Module):
    SUPPORTS_3D = True

    def __init__(self, n_channels: int, n_classes: int, spatial_dims: int = 2, base_filters: int = 64):
        super().__init__()
        self.n_channels   = n_channels
        self.n_classes    = n_classes
        self.spatial_dims = spatial_dims
        f, d = base_filters, spatial_dims      # f=64 reproduces the original 2D network

        # Encoder
        self.inc   = DoubleConv(n_channels, f, spatial_dims=d)
        self.down1 = Down(f,     f * 2,  d)
        self.down2 = Down(f * 2, f * 4,  d)
        self.down3 = Down(f * 4, f * 8,  d)
        self.down4 = Down(f * 8, f * 16, d)

        # Decoder with attention gates on skip connections
        self.up1 = UpAttention(in_channels=f * 16, skip_channels=f * 8, out_channels=f * 8, spatial_dims=d)
        self.up2 = UpAttention(in_channels=f * 8,  skip_channels=f * 4, out_channels=f * 4, spatial_dims=d)
        self.up3 = UpAttention(in_channels=f * 4,  skip_channels=f * 2, out_channels=f * 2, spatial_dims=d)
        self.up4 = UpAttention(in_channels=f * 2,  skip_channels=f,     out_channels=f,     spatial_dims=d)

        self.outc = Conv(d)(f, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x,  x3)
        x = self.up3(x,  x2)
        x = self.up4(x,  x1)
        return self.outc(x)
