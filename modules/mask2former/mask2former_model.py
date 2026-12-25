"""
modules/mask2former/mask2former_model.py
----------------------------------------
Mask2Former-style semantic segmentation (2D and 3D), simplified for this framework.
Reference: Cheng et al., CVPR 2022 (https://arxiv.org/abs/2112.01527)

Kept from the paper
  * ResNet backbone, multi-scale pixel decoder, per-pixel mask features (stride 4)
  * learnable object queries refined by a Transformer decoder with MASKED cross-attention
    (each query attends only to the foreground of its previous mask prediction),
    round-robin over 3 feature scales (strides 32 / 16 / 8), + self-attention + FFN
  * mask classification: per query a class distribution (C + "no object") and a mask,
    combined by the paper's semantic inference  S_c = sum_q p_q(c) * sigmoid(m_q)

Simplified (state this when reporting results)
  * pixel decoder is a convolutional FPN, NOT the multi-scale deformable-attention (MSDeformAttn) encoder
  * NO Hungarian matching / set-prediction loss and NO auxiliary decoder-layer losses:
    the semantic scores are returned as per-pixel logits (log of S_c) so the framework's usual
    loss (cross_entropy | dice | dice_ce) trains the whole network end to end
  * semantic inference is computed at stride 4 and then interpolated to the input size
  * fewer defaults (50 queries, 6 decoder layers) to fit 3D memory budgets

Args:
    n_channels, n_classes
    spatial_dims   : 2 | 3
    backbone_depth : 18 | 34 | 50 | 101
    pretrained     : ImageNet weights for the 2D backbone
    width          : backbone stem width (64 standard)
    hidden_dim     : transformer width (256)
    num_queries    : object queries (50)
    num_layers     : decoder layers, cycling over 3 scales (6)
    num_heads      : attention heads (8)
    dim_ffn        : FFN width (1024)
    mask_dim       : per-pixel embedding dim (256)
    dropout        : decoder dropout (0.0)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.common.nd import Conv, resize_to, interp_mode
from modules.common.resnet_nd import ResNetND


def _gn(c):
    return nn.GroupNorm(min(32, c), c)


def sine_pos_embed(spatial, C, device, temperature=10000.0):
    """N-D sinusoidal position embedding -> (prod(spatial), C)."""
    n   = len(spatial)
    per = (C // n) // 2 * 2
    feats = []
    for ax, sz in enumerate(spatial):
        pos   = (torch.arange(sz, device=device, dtype=torch.float32) + 0.5) / sz * 2 * math.pi
        dim_t = temperature ** (torch.arange(per // 2, device=device, dtype=torch.float32) / (per // 2))
        ang   = pos[:, None] / dim_t[None]
        emb   = torch.cat([ang.sin(), ang.cos()], dim=1)                       # sz x per
        shape = [1] * n; shape[ax] = sz
        feats.append(emb.view(*shape, per).expand(*spatial, per))
    pe = torch.cat(feats, dim=-1)
    if pe.shape[-1] < C:
        pe = F.pad(pe, (0, C - pe.shape[-1]))
    return pe.reshape(-1, C)


class PixelDecoderFPN(nn.Module):
    """FPN pixel decoder -> 3 multi-scale memory maps (s32, s16, s8) + mask features (s4)."""
    def __init__(self, in_channels, hidden, mask_dim, d):
        super().__init__()
        C = Conv(d)
        self.lateral = nn.ModuleList([nn.Sequential(C(c, hidden, 1, bias=False), _gn(hidden)) for c in in_channels])
        self.out     = nn.ModuleList([nn.Sequential(C(hidden, hidden, 3, padding=1, bias=False), _gn(hidden), nn.ReLU(inplace=True))
                                      for _ in in_channels])
        self.mask_proj = C(hidden, mask_dim, 1)
        self.d = d

    def forward(self, feats):                                   # feats = [c2, c3, c4, c5]
        lat = [l(f) for l, f in zip(self.lateral, feats)]
        outs = [None] * 4
        y = lat[3]
        outs[3] = self.out[3](y)
        for i in (2, 1, 0):
            y = lat[i] + resize_to(y, lat[i].shape[2:], self.d)
            outs[i] = self.out[i](y)
        mask_features = self.mask_proj(outs[0])
        return [outs[3], outs[2], outs[1]], mask_features        # strides 32, 16, 8 ; stride 4


class DecoderLayer(nn.Module):
    def __init__(self, dim, heads, ffn, dropout):
        super().__init__()
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_ = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn   = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(ffn, dim))
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, qpos, mem, mpos, attn_mask):
        q2 = self.cross(q + qpos, mem + mpos, mem, attn_mask=attn_mask, need_weights=False)[0]   # masked cross-attn
        q  = self.n1(q + self.drop(q2))
        qk = q + qpos
        q2 = self.self_(qk, qk, q, need_weights=False)[0]
        q  = self.n2(q + self.drop(q2))
        return self.n3(q + self.drop(self.ffn(q)))


class Mask2Former(nn.Module):
    SUPPORTS_3D = True

    def __init__(self, n_channels: int, n_classes: int, spatial_dims: int = 2,
                 backbone_depth: int = 50, pretrained: bool = False, width: int = 64,
                 hidden_dim: int = 256, num_queries: int = 50, num_layers: int = 6,
                 num_heads: int = 8, dim_ffn: int = 1024, mask_dim: int = 256,
                 dropout: float = 0.0):
        super().__init__()
        d = self.spatial_dims = spatial_dims
        self.n_channels, self.n_classes = n_channels, n_classes
        self.num_layers, self.num_heads = num_layers, num_heads

        self.backbone      = ResNetND(backbone_depth, n_channels, d, output_stride=32, pretrained=pretrained, width=width)
        self.pixel_decoder = PixelDecoderFPN(self.backbone.out_channels, hidden_dim, mask_dim, d)

        self.query_feat  = nn.Embedding(num_queries, hidden_dim)
        self.query_pos   = nn.Embedding(num_queries, hidden_dim)
        self.level_embed = nn.Embedding(3, hidden_dim)
        self.layers      = nn.ModuleList([DecoderLayer(hidden_dim, num_heads, dim_ffn, dropout) for _ in range(num_layers)])
        self.dec_norm    = nn.LayerNorm(hidden_dim)
        self.class_embed = nn.Linear(hidden_dim, n_classes + 1)             # + "no object"
        self.mask_embed  = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
                                         nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
                                         nn.Linear(hidden_dim, mask_dim))

    def _predict(self, q, mask_features, attn_size):
        q = self.dec_norm(q)
        cls = self.class_embed(q)                                            # B,Q,C+1
        me  = self.mask_embed(q)                                             # B,Q,mask_dim
        masks = torch.einsum("bqc,bc...->bq...", me, mask_features)          # B,Q,*s4
        attn = None
        if attn_size is not None:
            m = resize_to(masks, attn_size, self.spatial_dims)
            attn = (m.sigmoid().flatten(2) < 0.5)                            # True = masked out
            attn[attn.all(-1)] = False                                       # never mask every position
            attn = attn.unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1).detach()
        return cls, masks, attn

    def forward(self, x):
        size = x.shape[2:]
        ms_feats, mask_features = self.pixel_decoder(list(self.backbone(x).values()))
        B = x.shape[0]

        mems, mposes, sizes = [], [], []
        for lvl, f in enumerate(ms_feats):
            sizes.append(tuple(f.shape[2:]))
            mposes.append(sine_pos_embed(f.shape[2:], f.shape[1], f.device).to(f.dtype).unsqueeze(0).expand(B, -1, -1))
            mems.append(f.flatten(2).transpose(1, 2) + self.level_embed.weight[lvl][None, None])

        q    = self.query_feat.weight.unsqueeze(0).expand(B, -1, -1)
        qpos = self.query_pos.weight.unsqueeze(0).expand(B, -1, -1)

        cls, masks, attn = self._predict(q, mask_features, sizes[0])
        for i, layer in enumerate(self.layers):
            lvl = i % 3
            q   = layer(q, qpos, mems[lvl], mposes[lvl], attn)
            nxt = sizes[(i + 1) % 3] if i + 1 < len(self.layers) else None
            cls, masks, attn = self._predict(q, mask_features, nxt)

        # ── semantic inference (paper, Eq. for semantic segmentation), in fp32 ──
        with torch.autocast(device_type=x.device.type, enabled=False):
            cls_p  = cls.float().softmax(-1)[..., :-1]                       # B,Q,C
            mask_p = masks.float().sigmoid()                                 # B,Q,*s4
            sem    = torch.einsum("bqc,bq...->bc...", cls_p, mask_p)         # B,C,*s4
            sem    = resize_to(sem, size, self.spatial_dims)
            return torch.log(sem.clamp_min(1e-6))                            # logits for CE / Dice
