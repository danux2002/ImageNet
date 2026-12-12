#
# Vendored MobileViTv3-v1 (Route 2 of PLAN_KD_MOBILEVITV3.md).
#
# Derived from:
#   * apple/ml-cvnets @ d38a116fe134a8cd5db18670764fdaafd39a5d4f
#     (ConvLayer, InvertedResidual, MultiHeadAttention, TransformerEncoder, BaseEncoder,
#      make_divisible). Copyright (C) 2020-2021 Apple Inc. All Rights Reserved.
#      See LICENSE_cvnets_apple.txt in this folder.
#   * micronDLA/MobileViTv3, folder MobileViTv3-v1 (MobileViTv3Block, MobileViTv3 model,
#     the *_v3 configurations). Copyright Micron Technology, Inc.
#     See LICENSE_mobilevitv3_micron.txt in this folder.
#
# Changes from the originals (behaviour-preserving):
#   * the cvnets `opts` namespace is replaced by plain constructor arguments;
#   * profiling / __repr__ / argparse helpers are removed;
#   * attention can use torch's fused scaled_dot_product_attention (same maths as the
#     original softmax(QK^T * d^-0.5) V; set MultiHeadAttention.USE_SDPA = False to get the
#     original explicit matmul path, e.g. for FLOP counting with fvcore).
# Submodule names are kept identical so the released checkpoints load with strict=True.
#
import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def make_divisible(v, divisor: int = 8, min_value: Optional[int] = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


# --------------------------------------------------------------------------------------
# configurations (MobileViTv3-v1 cvnets/models/classification/config/mobilevit.py)
# --------------------------------------------------------------------------------------
def _mit(out_ch, tr_ch, ffn, n_blocks, exp):
    return {"out_channels": out_ch, "transformer_channels": tr_ch, "ffn_dim": ffn,
            "transformer_blocks": n_blocks, "patch_h": 2, "patch_w": 2, "stride": 2,
            "mv_expand_ratio": exp, "block_type": "mobilevit"}


def _mv2(out_ch, n_blocks, stride, exp):
    return {"out_channels": out_ch, "expand_ratio": exp, "num_blocks": n_blocks,
            "stride": stride, "block_type": "mv2"}


def get_configuration(mode: str) -> Dict:
    mode = mode.lower()
    if mode == "xx_small_v3":
        e = 2
        return {"layer1": _mv2(16, 1, 1, e), "layer2": _mv2(24, 3, 2, e),
                "layer3": _mit(64, 64, 128, 2, e), "layer4": _mit(80, 80, 160, 4, e),
                "layer5": _mit(128, 96, 192, 3, e), "last_layer_exp_factor": 4}
    if mode == "x_small_v3":
        e = 4
        return {"layer1": _mv2(32, 1, 1, e), "layer2": _mv2(48, 3, 2, e),
                "layer3": _mit(96, 96, 192, 2, e), "layer4": _mit(160, 120, 240, 4, e),
                "layer5": _mit(160, 144, 288, 3, e), "last_layer_exp_factor": 4}
    if mode == "small_v3":
        e = 4
        return {"layer1": _mv2(32, 1, 1, e), "layer2": _mv2(64, 3, 2, e),
                "layer3": _mit(128, 144, 288, 2, e), "layer4": _mit(256, 192, 384, 4, e),
                "layer5": _mit(320, 240, 480, 3, e), "last_layer_exp_factor": 4}
    raise NotImplementedError(f"mode {mode!r} is not vendored (use small_v3 / x_small_v3 / xx_small_v3)")


# yaml values from MobileViTv3-v1/config/classification/mobilevitv3_*_oneserver.yaml
VARIANTS = {
    "S": dict(mode="small_v3", dropout=0.1),
    "XS": dict(mode="x_small_v3", dropout=0.1),
    "XXS": dict(mode="xx_small_v3", dropout=0.05),
}


# --------------------------------------------------------------------------------------
# layers
# --------------------------------------------------------------------------------------
class ConvLayer(nn.Module):
    """conv -> BatchNorm2d -> SiLU(swish), keys block.conv / block.norm like cvnets."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1,
                 bias=False, use_norm=True, use_act=True):
        super().__init__()
        padding = (int((kernel_size - 1) / 2) * dilation,) * 2
        block = nn.Sequential()
        block.add_module("conv", nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                                           padding=padding, dilation=dilation, groups=groups,
                                           bias=bias))
        if use_norm:
            block.add_module("norm", nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1))
        if use_act:
            block.add_module("act", nn.SiLU())
        self.block = block

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, dilation=1):
        super().__init__()
        assert stride in (1, 2)
        hidden_dim = make_divisible(int(round(in_channels * expand_ratio)), 8)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        block = nn.Sequential()
        if expand_ratio != 1:
            block.add_module("exp_1x1", ConvLayer(in_channels, hidden_dim, 1, use_act=True, use_norm=True))
        block.add_module("conv_3x3", ConvLayer(hidden_dim, hidden_dim, 3, stride=stride, groups=hidden_dim,
                                               use_act=True, use_norm=True, dilation=dilation))
        block.add_module("red_1x1", ConvLayer(hidden_dim, out_channels, 1, use_act=False, use_norm=True))
        self.block = block

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x) if self.use_res_connect else self.block(x)


class MultiHeadAttention(nn.Module):
    USE_SDPA = True  # class-level switch; False = original explicit matmul path

    def __init__(self, embed_dim, num_heads, attn_dropout=0.0, bias=True):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.attn_dropout = nn.Dropout(p=attn_dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.num_heads = num_heads
        self.embed_dim = embed_dim

    def forward(self, x: Tensor) -> Tensor:
        b_sz, n_patches, _ = x.shape
        # [B, N, 3, h, c] -> [B, h, 3, N, c]   (same layout as cvnets forward_other)
        qkv = self.qkv_proj(x).reshape(b_sz, n_patches, 3, self.num_heads, -1).transpose(1, 3)
        query, key, value = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.USE_SDPA:
            out = F.scaled_dot_product_attention(
                query, key, value,
                dropout_p=self.attn_dropout.p if self.training else 0.0)
        else:
            attn = torch.matmul(query * self.scaling, key.transpose(2, 3))
            attn = self.attn_dropout(torch.softmax(attn, dim=-1))
            out = torch.matmul(attn, value)
        out = out.transpose(1, 2).reshape(b_sz, n_patches, -1)
        return self.out_proj(out)


class TransformerEncoder(nn.Module):
    """pre-norm transformer layer, keys pre_norm_mha.{0,1} / pre_norm_ffn.{0,1,4} like cvnets."""

    def __init__(self, embed_dim, ffn_latent_dim, num_heads=8, attn_dropout=0.0, dropout=0.1,
                 ffn_dropout=0.0):
        super().__init__()
        self.pre_norm_mha = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=1e-5),
            MultiHeadAttention(embed_dim, num_heads, attn_dropout=attn_dropout, bias=True),
            nn.Dropout(p=dropout),
        )
        self.pre_norm_ffn = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=1e-5),
            nn.Linear(embed_dim, ffn_latent_dim, bias=True),
            nn.SiLU(),
            nn.Dropout(p=ffn_dropout),
            nn.Linear(ffn_latent_dim, embed_dim, bias=True),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.pre_norm_mha(x)
        x = x + self.pre_norm_ffn(x)
        return x


class MobileViTv3Block(nn.Module):
    def __init__(self, in_channels, transformer_dim, ffn_dim, n_transformer_blocks=2, head_dim=32,
                 attn_dropout=0.0, dropout=0.1, ffn_dropout=0.0, patch_h=2, patch_w=2,
                 conv_ksize=3, dilation=1, no_fusion=False):
        super().__init__()
        # v3: depthwise 3x3 in local_rep
        self.local_rep = nn.Sequential()
        self.local_rep.add_module("conv_3x3", ConvLayer(in_channels, in_channels, conv_ksize, stride=1,
                                                        use_norm=True, use_act=True, dilation=dilation,
                                                        groups=in_channels))
        self.local_rep.add_module("conv_1x1", ConvLayer(in_channels, transformer_dim, 1, stride=1,
                                                        use_norm=False, use_act=False))
        assert transformer_dim % head_dim == 0
        num_heads = transformer_dim // head_dim
        global_rep = [TransformerEncoder(transformer_dim, ffn_dim, num_heads=num_heads,
                                         attn_dropout=attn_dropout, dropout=dropout,
                                         ffn_dropout=ffn_dropout)
                      for _ in range(n_transformer_blocks)]
        global_rep.append(nn.LayerNorm(transformer_dim, eps=1e-5))
        self.global_rep = nn.Sequential(*global_rep)
        self.conv_proj = ConvLayer(transformer_dim, in_channels, 1, stride=1, use_norm=True, use_act=True)
        # v3: fuse local + global features with a 1x1 conv
        self.fusion = None if no_fusion else ConvLayer(transformer_dim + in_channels, in_channels, 1,
                                                       stride=1, use_norm=True, use_act=True)
        self.patch_h, self.patch_w = patch_h, patch_w
        self.patch_area = patch_h * patch_w

    def unfolding(self, feature_map: Tensor) -> Tuple[Tensor, Dict]:
        patch_w, patch_h = self.patch_w, self.patch_h
        patch_area = patch_w * patch_h
        batch_size, in_channels, orig_h, orig_w = feature_map.shape
        new_h = int(math.ceil(orig_h / patch_h) * patch_h)
        new_w = int(math.ceil(orig_w / patch_w) * patch_w)
        interpolate = False
        if new_w != orig_w or new_h != orig_h:
            feature_map = F.interpolate(feature_map, size=(new_h, new_w), mode="bilinear", align_corners=False)
            interpolate = True
        num_patch_w, num_patch_h = new_w // patch_w, new_h // patch_h
        num_patches = num_patch_h * num_patch_w
        x = feature_map.reshape(batch_size * in_channels * num_patch_h, patch_h, num_patch_w, patch_w)
        x = x.transpose(1, 2)
        x = x.reshape(batch_size, in_channels, num_patches, patch_area)
        x = x.transpose(1, 3)
        patches = x.reshape(batch_size * patch_area, num_patches, -1)
        info = {"orig_size": (orig_h, orig_w), "batch_size": batch_size, "interpolate": interpolate,
                "total_patches": num_patches, "num_patches_w": num_patch_w, "num_patches_h": num_patch_h}
        return patches, info

    def folding(self, patches: Tensor, info: Dict) -> Tensor:
        patches = patches.contiguous().view(info["batch_size"], self.patch_area, info["total_patches"], -1)
        batch_size, _, _, channels = patches.size()
        nh, nw = info["num_patches_h"], info["num_patches_w"]
        patches = patches.transpose(1, 3)
        fm = patches.reshape(batch_size * channels * nh, nw, self.patch_h, self.patch_w)
        fm = fm.transpose(1, 2)
        fm = fm.reshape(batch_size, channels, nh * self.patch_h, nw * self.patch_w)
        if info["interpolate"]:
            fm = F.interpolate(fm, size=info["orig_size"], mode="bilinear", align_corners=False)
        return fm

    def forward(self, x: Tensor) -> Tensor:
        res = x
        fm_conv = self.local_rep(x)
        patches, info = self.unfolding(fm_conv)
        patches = self.global_rep(patches)
        fm = self.folding(patches, info)
        fm = self.conv_proj(fm)
        if self.fusion is not None:
            fm = self.fusion(torch.cat((fm_conv, fm), dim=1))
        return fm + res


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
class MobileViTv3(nn.Module):
    """MobileViTv3-v1 classifier. `extract_features` -> (N, C, h, w) before global pooling."""

    def __init__(self, mode="small_v3", num_classes=1000, classifier_dropout=0.1, dropout=0.1,
                 attn_dropout=0.0, ffn_dropout=0.0, number_heads=4, conv_ksize=3):
        super().__init__()
        cfg = get_configuration(mode)
        self.dilation = 1
        self._mit_kw = dict(dropout=dropout, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout,
                            number_heads=number_heads, conv_ksize=conv_ksize)
        out_channels = 16
        self.conv_1 = ConvLayer(3, out_channels, 3, stride=2, use_norm=True, use_act=True)
        in_ch = out_channels
        self.layer_1, in_ch = self._make_layer(in_ch, cfg["layer1"])
        self.layer_2, in_ch = self._make_layer(in_ch, cfg["layer2"])
        self.layer_3, in_ch = self._make_layer(in_ch, cfg["layer3"])
        self.layer_4, in_ch = self._make_layer(in_ch, cfg["layer4"])
        self.layer_5, in_ch = self._make_layer(in_ch, cfg["layer5"])
        exp_channels = min(cfg["last_layer_exp_factor"] * in_ch, 960)
        self.conv_1x1_exp = ConvLayer(in_ch, exp_channels, 1, stride=1, use_act=True, use_norm=True)
        self.out_channels = exp_channels
        self.classifier = nn.Sequential()
        self.classifier.add_module("global_pool", _GlobalMeanPool())
        if 0.0 < classifier_dropout < 1.0:
            self.classifier.add_module("dropout", nn.Dropout(p=classifier_dropout, inplace=True))
        self.classifier.add_module("fc", nn.Linear(exp_channels, num_classes, bias=True))

    def _make_layer(self, in_ch, cfg):
        if cfg["block_type"] == "mobilevit":
            return self._make_mit_layer(in_ch, cfg)
        block = []
        for i in range(cfg["num_blocks"]):
            stride = cfg["stride"] if i == 0 else 1
            block.append(InvertedResidual(in_ch, cfg["out_channels"], stride, cfg["expand_ratio"]))
            in_ch = cfg["out_channels"]
        return nn.Sequential(*block), in_ch

    def _make_mit_layer(self, in_ch, cfg):
        block = []
        if cfg["stride"] == 2:
            block.append(InvertedResidual(in_ch, cfg["out_channels"], 2, cfg["mv_expand_ratio"],
                                          dilation=self.dilation))
            in_ch = cfg["out_channels"]
        tr_dim = cfg["transformer_channels"]
        head_dim = tr_dim // self._mit_kw["number_heads"]
        block.append(MobileViTv3Block(
            in_ch, tr_dim, cfg["ffn_dim"], n_transformer_blocks=cfg["transformer_blocks"],
            head_dim=head_dim, attn_dropout=self._mit_kw["attn_dropout"], dropout=self._mit_kw["dropout"],
            ffn_dropout=self._mit_kw["ffn_dropout"], patch_h=cfg["patch_h"], patch_w=cfg["patch_w"],
            conv_ksize=self._mit_kw["conv_ksize"]))
        return nn.Sequential(*block), in_ch

    def stages(self):
        return [self.conv_1, self.layer_1, self.layer_2, self.layer_3, self.layer_4, self.layer_5,
                self.conv_1x1_exp]

    def extract_features(self, x: Tensor) -> Tensor:
        for s in self.stages():
            x = s(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.extract_features(x))


class _GlobalMeanPool(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.mean(dim=(-2, -1))


def build_vendor_mobilevitv3(variant: str = "S", num_classes: int = 1000) -> MobileViTv3:
    v = VARIANTS[variant.upper()]
    return MobileViTv3(mode=v["mode"], num_classes=num_classes, dropout=v["dropout"])
