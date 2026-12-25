""" Parts of the U-Net model """

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.common.nd import Conv, BatchNorm, MaxPool, ConvTranspose, interp_mode, pad_to


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None, spatial_dims=2):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        C, BN = Conv(spatial_dims), BatchNorm(spatial_dims)
        self.double_conv = nn.Sequential(
            C(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            BN(mid_channels),
            nn.ReLU(inplace=True),
            C(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            BN(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels, spatial_dims=2):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            MaxPool(spatial_dims)(2),
            DoubleConv(in_channels, out_channels, spatial_dims=spatial_dims)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True, spatial_dims=2):
        super().__init__()
        if bilinear:   # "bilinear" == linear interpolation (trilinear when spatial_dims=3)
            self.up = nn.Upsample(scale_factor=2, mode=interp_mode(spatial_dims), align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, spatial_dims=spatial_dims)
        else:
            self.up = ConvTranspose(spatial_dims)(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, spatial_dims=spatial_dims)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x1 = pad_to(x1, x2)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels, spatial_dims=2):
        super(OutConv, self).__init__()
        self.conv = Conv(spatial_dims)(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)
