"""
modules/common/resnet_nd.py
---------------------------
ResNet backbone for 2D *and* 3D inputs.

The module / parameter names (conv1, bn1, layer1..4, downsample.0/1, conv1-3 ...)
mirror torchvision's ResNet exactly, so for spatial_dims=2 the ImageNet weights of
torchvision can be loaded with `pretrained=True`.  For spatial_dims=3 the network is
trained from scratch.

    net   = ResNetND(depth=50, in_channels=3, spatial_dims=2, output_stride=16)
    feats = net(x)        # dict: c1 (stride 4) c2 (4) c3 (8/…) c4 (…) c5 (…)
    net.out_channels      # channels of [layer1, layer2, layer3, layer4]
"""
import torch
import torch.nn as nn

from modules.common.nd import Conv, BatchNorm, MaxPool

_CFG = {                     # block type, blocks per stage
    18:  ("basic",      [2, 2, 2, 2]),
    34:  ("basic",      [3, 4, 6, 3]),
    50:  ("bottleneck", [3, 4, 6, 3]),
    101: ("bottleneck", [3, 4, 23, 3]),
}
_TV_NAME = {18: "resnet18", 34: "resnet34", 50: "resnet50", 101: "resnet101"}


class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, d=2):
        super().__init__()
        C, BN = Conv(d), BatchNorm(d)
        self.conv1 = C(inplanes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1   = BN(planes)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = C(planes, planes, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn2   = BN(planes)
        self.downsample = downsample

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, d=2):
        super().__init__()
        C, BN = Conv(d), BatchNorm(d)
        self.conv1 = C(inplanes, planes, 1, bias=False)
        self.bn1   = BN(planes)
        self.conv2 = C(planes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn2   = BN(planes)
        self.conv3 = C(planes, planes * 4, 1, bias=False)
        self.bn3   = BN(planes * 4)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + idt)


class ResNetND(nn.Module):
    """
    Args:
        depth         : 18 | 34 | 50 | 101
        in_channels   : input channels
        spatial_dims  : 2 or 3
        output_stride : 32 (plain ResNet), 16 or 8 (atrous: last stage(s) dilated, DeepLab style)
        pretrained    : load torchvision ImageNet weights (2D only; skipped for 3D)
        width         : stem width (64 = standard). Reduce (e.g. 32) for 3D to save memory.
    """
    def __init__(self, depth=50, in_channels=3, spatial_dims=2, output_stride=32,
                 pretrained=False, width=64):
        super().__init__()
        if depth not in _CFG:
            raise ValueError(f"depth must be one of {sorted(_CFG)}")
        d = self.d = spatial_dims
        C, BN = Conv(d), BatchNorm(d)
        kind, layers = _CFG[depth]
        block = BasicBlock if kind == "basic" else Bottleneck
        self.inplanes, self.dilation = width, 1

        self.conv1   = C(in_channels, width, 7, stride=2, padding=3, bias=False)
        self.bn1     = BN(width)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = MaxPool(d)(kernel_size=3, stride=2, padding=1)

        if output_stride not in (8, 16, 32):
            raise ValueError("output_stride must be 8, 16 or 32")
        dil = {32: (False, False, False), 16: (False, False, True), 8: (False, True, True)}[output_stride]
        self.layer1 = self._make_layer(block, width,     layers[0], 1, False, d)
        self.layer2 = self._make_layer(block, width * 2, layers[1], 2, dil[0], d)
        self.layer3 = self._make_layer(block, width * 4, layers[2], 2, dil[1], d)
        self.layer4 = self._make_layer(block, width * 8, layers[3], 2, dil[2], d)
        e = block.expansion
        self.out_channels = [width * e, width * 2 * e, width * 4 * e, width * 8 * e]

        if pretrained:
            self._load_torchvision(depth, in_channels)

    def _make_layer(self, block, planes, n, stride, dilate, d):
        C, BN = Conv(d), BatchNorm(d)
        prev_dil = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        down = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            down = nn.Sequential(C(self.inplanes, planes * block.expansion, 1, stride=stride, bias=False),
                                 BN(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, prev_dil, down, d)]
        self.inplanes = planes * block.expansion
        layers += [block(self.inplanes, planes, 1, self.dilation, None, d) for _ in range(1, n)]
        return nn.Sequential(*layers)

    def _load_torchvision(self, depth, in_channels):
        if self.d != 2:
            print("[ResNetND] pretrained weights exist for 2D only -> training the 3D backbone from scratch.")
            return
        import torchvision
        tv = getattr(torchvision.models, _TV_NAME[depth])(weights="IMAGENET1K_V1")
        sd = {k: v for k, v in tv.state_dict().items() if not k.startswith("fc.")}
        own = self.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}   # skips conv1 if in_channels != 3
        self.load_state_dict(sd, strict=False)
        print(f"[ResNetND] loaded {len(sd)}/{len(own)} tensors from torchvision {_TV_NAME[depth]} (ImageNet).")

    def forward(self, x):
        x  = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)      # stride 4
        c3 = self.layer2(c2)     # stride 8
        c4 = self.layer3(c3)     # stride 16 (or 8 if output_stride=8)
        c5 = self.layer4(c4)     # stride 32 (or 16 / 8)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}
