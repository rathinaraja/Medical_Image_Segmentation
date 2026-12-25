""" Full assembly of the parts to form the complete U-Net network """

import torch
import torch.nn as nn
from modules.unet.unet_parts import DoubleConv, Down, Up, OutConv


class UNet(nn.Module):
    SUPPORTS_3D = True

    def __init__(self, n_channels: int, n_classes: int, bilinear: bool = False, spatial_dims: int = 2, base_filters: int = 64):
        super(UNet, self).__init__()
        self.spatial_dims = spatial_dims
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        f, d = base_filters, spatial_dims        # f=64 reproduces the original 2D U-Net
        self.inc   = DoubleConv(n_channels, f, spatial_dims=d)
        self.down1 = Down(f,     f * 2,  d)
        self.down2 = Down(f * 2, f * 4,  d)
        self.down3 = Down(f * 4, f * 8,  d)
        factor     = 2 if bilinear else 1
        self.down4 = Down(f * 8, f * 16 // factor, d)
        self.up1   = Up(f * 16, f * 8 // factor, bilinear, d)
        self.up2   = Up(f * 8,  f * 4 // factor, bilinear, d)
        self.up3   = Up(f * 4,  f * 2 // factor, bilinear, d)
        self.up4   = Up(f * 2,  f,               bilinear, d)
        self.outc  = OutConv(f, n_classes, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1     = self.inc(x)
        x2     = self.down1(x1)
        x3     = self.down2(x2)
        x4     = self.down3(x3)
        x5     = self.down4(x4)
        x      = self.up1(x5, x4)
        x      = self.up2(x,  x3)
        x      = self.up3(x,  x2)
        x      = self.up4(x,  x1)
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        """Activate gradient checkpointing to reduce memory at the cost of speed."""
        for name in ['inc','down1','down2','down3','down4','up1','up2','up3','up4','outc']:
            setattr(self, name, torch.utils.checkpoint.checkpoint_wrapper(getattr(self, name)))
