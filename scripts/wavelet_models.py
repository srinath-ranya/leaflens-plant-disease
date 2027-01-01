"""Wavelet-based models reproduced from the papers (7 Dec 2026).

All models expose the timm interface used by train.py, evaluate.py and the analysis scripts:
forward_features(x), forward_head(x, pre_logits=False), get_classifier(), and a `blocks` / `stages` Sequential.

arch name          paper                                              what is reproduced / adapted
-----------------  -------------------------------------------------  ------------------------------------------------------
wavkan_effb0       Bozorgasl & Chen 2024, Wav-KAN (arXiv 2405.12832)   Wav-KAN classifier [1280, 64, C], DoG mother wavelet,
                                                                      per-edge (weight, translation, scale) + SiLU base path,
                                                                      batch norm after each layer (as in the paper), on an
                                                                      ImageNet EfficientNet-B0 backbone.
wavkan_vits        Dey et al. 2025, Hyb-KAN ViT, "Wav-KAN ViT" (DoG)   Every encoder MLP becomes a Wav-KAN block: the pretrained
                   (arXiv 2505.04740); same block as the KAN-ViT       MLP is the base path, plus a learnable DoG wavelet
                   evaluation framework (Bradley)                      function of the MLP input (6 wavelets per channel group). Adapted for fine-tuning:
                                                                      wavelet functions shared per channel group (as in KAT,
                                                                      Yang & Wang ICLR 2025) and a zero-initialised gate (as
                                                                      in RF-KAN), because per-edge Wav-KAN on 384x1536 per
                                                                      token would need ~30 GB of activations, and the papers
                                                                      train from scratch on ImageNet (300 epochs), not possible here.
hybkan_vits        Dey et al. 2025, Hybrid-1 (Wav-KAN encoder +        wavkan_vits + Efficient-KAN head (B-spline, grid 5,
                   Eff-KAN head, their best: 84.5% ImageNet top-1)     order 3, grid range [-1.5, 1.5], paper Table 1).
wavkanconv         Drokin 2024 (arXiv 2407.01092) WavKANConv;          Wavelet KAN convolution: per-edge learnable functions on a
                   Azam & Akhtar 2024 (arXiv 2406.09087)               DoG wavelet basis (M = 4 per input channel, learnable
                                                                      translation and scale) + SiLU base conv. Matched 4-layer
                                                                      backbone 32-64-128-256 (RF-KAN protocol), from scratch.
                                                                      (Fully per-edge translations/scales: 43 s/batch, 13.5 GB.)
rfkan              Mereu et al. 2026, RF-KAN (arXiv 2606.24371)        Filters built from R oriented ridge profiles, each a sum
                                                                      of M real Morlet atoms with learnable widths, orientation
                                                                      and frequency; amplitudes content-adaptive (routing net,
                                                                      near-zero init); values enter linearly; dense 1x1
                                                                      projection + BN. Same 4-layer backbone, from scratch.

The two from-scratch backbones resize the 224 px input to 112 px internally (the papers use 32 px CIFAR images; at 224 px
the per-edge WavKANConv would not fit in 8 GB). Wavelet layers are gradient-checkpointed to bound memory.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

WAVELET_ARCHS = ("wavkan_effb0", "wavkan_vits", "hybkan_vits", "wavkanconv", "rfkan")
BASE_ARCH = {"wavkan_effb0": "efficientnet_b0", "wavkan_vits": "vit_small_patch16_224",
             "hybkan_vits": "vit_small_patch16_224"}          # ImageNet backbone of the wrappers (None = from scratch)


def dog(t: torch.Tensor) -> torch.Tensor:
    """Derivative-of-Gaussian mother wavelet, as in the Wav-KAN code: psi(t) = -t exp(-t^2/2)."""
    return -t * torch.exp(-0.5 * t * t)


def morlet(t: torch.Tensor, w0) -> torch.Tensor:
    """Real Morlet atom, as in RF-KAN: psi(t) = cos(w0 t) exp(-t^2/2)."""
    return torch.cos(w0 * t) * torch.exp(-0.5 * t * t)


# --------------------------------------------------------------------------------------------- 1. Wav-KAN (dense)
class WavKANLinear(nn.Module):
    """Wav-KAN layer (Bozorgasl & Chen): y_i = sum_j w_ij psi((x_j - tau_ij) / s_ij) + base(SiLU(x)), then BN."""

    def __init__(self, d_in: int, d_out: int, bn: bool = True):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_out, d_in))
        self.translation = nn.Parameter(torch.zeros(d_out, d_in))
        self.wavelet_weights = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.kaiming_uniform_(self.wavelet_weights, a=math.sqrt(5))
        self.base = nn.Linear(d_in, d_out, bias=False)        # kept as nn.Linear so tools that look for the head find it
        self.bn = nn.BatchNorm1d(d_out) if bn else nn.Identity()

    def _wavelet(self, x):
        t = (x[:, None, :] - self.translation) / self.scale     # (B, out, in)
        return (dog(t) * self.wavelet_weights).sum(-1)

    def forward(self, x):
        w = checkpoint(self._wavelet, x, use_reentrant=False) if self.training else self._wavelet(x)
        return self.bn(w + self.base(F.silu(x)))


class WavKANHead(nn.Sequential):
    def __init__(self, d_in: int, n_classes: int, hidden: int = 64):
        super().__init__(WavKANLinear(d_in, hidden), WavKANLinear(hidden, n_classes, bn=False))


# ----------------------------------------------------------------------------- 2. Wav-KAN block inside a ViT MLP
class WavKANAct(nn.Module):
    """Wav-KAN function on a layer input, shared per channel group g (KAT's grouping):
    out = base(x) + gate * sum_k a_gk psi((x - mu_gk) / sigma_gk), psi = DoG; gate = 0 at init (the block starts as the
    pretrained MLP, i.e. the Wav-KAN base path). base = identity on the input of the first MLP layer.

    7 Dec, measured on the RTX 4060 (batch 64): on the 1536-d hidden units the direct form took 1.6 s per batch (~5 h
    per combined-dataset run; baseline ViT-S 0.15 s) and a grid-lookup form 5.4 s (atomic scatter into the table). KAN
    layers put their functions on the layer INPUT (Wav-KAN; KAT's group-KAN replaces an MLP layer by W F(x); Hyb-KAN's
    Algorithm 3 transforms x^(l-1)), so the wavelets act on the 384-d input of fc1 (4x fewer values)."""

    def __init__(self, dim: int, groups: int = 8, n_wavelets: int = 6, base: str = "identity"):
        super().__init__()
        self.groups, self.dim, self.base_kind = groups, dim, base
        self.mu = nn.Parameter(torch.linspace(-2, 2, n_wavelets).repeat(groups, 1))    # translations (paper: 6 scales)
        self.log_sigma = nn.Parameter(torch.zeros(groups, n_wavelets))                 # scales, initial 1.0
        self.amp = nn.Parameter(0.1 * torch.randn(groups, n_wavelets))
        self.gate = nn.Parameter(torch.zeros(1))

    def base(self, x):
        return F.gelu(x) if self.base_kind == "gelu" else x

    def _wavelet(self, h):
        shp = h.shape
        hg = h.reshape(*shp[:-1], self.groups, self.dim // self.groups, 1)              # (..., G, D/G, 1)
        dt = h.dtype                                                                   # fp16 under autocast
        t = (hg - self.mu[:, None, :].to(dt)) / self.log_sigma.exp()[:, None, :].to(dt)
        return (dog(t) * self.amp[:, None, :].to(dt)).sum(-1).reshape(shp)

    def forward(self, h):
        w = checkpoint(self._wavelet, h, use_reentrant=False) if self.training else self._wavelet(h)
        return self.base(h) + self.gate * w


# ---------------------------------------------------------------------------------- 3. Efficient-KAN (B-spline)
class EffKANLinear(nn.Module):
    """Efficient-KAN layer (Blealtan; used by Hyb-KAN ViT): base Linear(SiLU(x)) + B-spline expansion per edge."""

    def __init__(self, d_in, d_out, grid_size=5, order=3, grid_range=(-1.5, 1.5)):
        super().__init__()
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-order, grid_size + order + 1) * h + grid_range[0]
        self.register_buffer("grid", grid.expand(d_in, -1).contiguous())
        self.order = order
        self.base = nn.Linear(d_in, d_out)
        self.spline_weight = nn.Parameter(0.1 * torch.randn(d_out, d_in, grid_size + order) / math.sqrt(d_in))

    def b_splines(self, x):
        g = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.order + 1):
            bases = ((x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * bases[..., :-1]
                     + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * bases[..., 1:])
        return bases                                                                  # (B, in, grid+order)

    def forward(self, x):
        spline = torch.einsum("bik,oik->bo", self.b_splines(x), self.spline_weight)
        return self.base(F.silu(x)) + spline


def _vit(n_classes, pretrained, hybrid: bool):
    import timm
    m = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=n_classes)
    for blk in m.blocks:   # Wav-KAN on the input of the first MLP layer (see WavKANAct)
        blk.mlp.fc1 = nn.Sequential(WavKANAct(blk.mlp.fc1.in_features), blk.mlp.fc1)
    if hybrid:
        m.head = EffKANLinear(m.embed_dim, n_classes)
    return m


def _effb0(n_classes, pretrained):
    import timm
    m = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=n_classes)
    m.classifier = WavKANHead(m.num_features, n_classes)
    return m


# ------------------------------------------------------------------------ 4/5. from-scratch 4-layer backbones
class WavKANConv2d(nn.Module):
    """Wavelet KAN convolution (WavKANConv): every (out, in, kernel position) edge carries its own learnable function
    phi_oik(x) = sum_m W_oimk psi((x - tau_im) / s_im), on a DoG wavelet basis of M wavelets per INPUT channel with
    learnable translations tau and scales s, + a SiLU base conv (as in the Wav-KAN / torch-conv-kan layers).

    7 Dec: the fully per-edge form (tau, s per (out, in) pair, as in Drokin's WavKANConv) measured 43 s per batch of 64
    and 13.5 GB at 112 px; it materialises a (B, out, in, H, W) tensor. Sharing the wavelet translations/scales per
    input channel while keeping per-edge coefficients is the formulation of the efficient KAN convolutions (Eff-KAN,
    Drokin's KAGNConv) and costs a conv with (M + 1) x the input channels."""

    def __init__(self, c_in, c_out, k=3, M=4):
        super().__init__()
        self.c_in, self.c_out, self.k, self.M = c_in, c_out, k, M
        self.translation = nn.Parameter(torch.linspace(-1.5, 1.5, M).repeat(c_in, 1)[None, :, :, None, None])  # (1,in,M,1,1)
        self.scale = nn.Parameter(torch.ones(1, c_in, M, 1, 1))
        self.wavelet_conv = nn.Conv2d(c_in * M, c_out, k, padding=k // 2, bias=False)   # per-edge coefficients W_oimk
        self.base = nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False)

    def basis(self, x):
        B, C, H, W = x.shape
        t = (x[:, :, None] - self.translation) / self.scale                        # (B, in, M, H, W)
        return dog(t).reshape(B, C * self.M, H, W)

    def _wavelet(self, x):
        return self.wavelet_conv(self.basis(x))

    def forward(self, x):
        return self._wavelet(x) + self.base(F.silu(x))


class RFKANConv2d(nn.Module):
    """RF-KAN: filter w_s(u) = sum_r phi_sr(<u, n_sr>), phi_sr(t) = sum_m a_srm(P) Morlet((t - mu_m) / sigma_srm);
    the response z_sc = sum_u w_s(u) x_c(u) is linear in the values; z -> dense 1x1 projection."""

    def __init__(self, c_in, c_out, k=5, S=8, R=2, M=4):
        super().__init__()
        self.c_in, self.k, self.S, self.R, self.M = c_in, k, S, R, M
        lin = torch.linspace(-1, 1, k)
        uu, vv = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("u", torch.stack([uu, vv], -1).reshape(-1, 2))            # (k*k, 2)
        self.register_buffer("mu", torch.linspace(-1, 1, M))
        self.theta = nn.Parameter(torch.rand(S, R) * math.pi)                         # ridge orientations
        self.log_sigma = nn.Parameter(torch.full((S, R, M), math.log(0.5)))           # atom widths
        self.w0 = nn.Parameter(torch.full((S, R), 3.0))                               # Morlet central frequency
        self.amp = nn.Parameter(torch.randn(S, R, M) / math.sqrt(R * M))              # base amplitudes
        self.route = nn.Conv2d(1, S * R * M, 3, padding=1)                            # content-adaptive correction
        nn.init.normal_(self.route.weight, std=1e-3); nn.init.zeros_(self.route.bias)  # near zero, not exactly zero
        self.proj = nn.Conv2d(S * c_in, c_out, 1, bias=False)

    def atoms(self):
        n = torch.stack([self.theta.cos(), self.theta.sin()], -1)                       # (S, R, 2)
        t = torch.einsum("pd,srd->srp", self.u, n)                                     # (S, R, k*k)
        z = (t[:, :, None, :] - self.mu[None, None, :, None]) / self.log_sigma.exp()[..., None]
        return morlet(z, self.w0[:, :, None, None])                                    # (S, R, M, k*k)

    def _respond(self, x):
        B, C, H, W = x.shape
        A = self.atoms().reshape(-1, 1, self.k, self.k)                                # (SRM, 1, k, k)
        resp = F.conv2d(x.reshape(B * C, 1, H, W), A, padding=self.k // 2)             # (B*C, SRM, H, W)
        resp = resp.reshape(B, C, self.S, self.R * self.M, H, W)
        a = self.amp.reshape(1, self.S, self.R * self.M, 1, 1) + \
            self.route(x.mean(1, keepdim=True)).reshape(B, self.S, self.R * self.M, H, W)
        z = torch.einsum("bcsmhw,bsmhw->bschw", resp, a)                               # linear in the values
        return z.reshape(B, self.S * C, H, W)

    def forward(self, x):
        z = checkpoint(self._respond, x, use_reentrant=False) if self.training else self._respond(x)
        return self.proj(z)


class SmallWaveletNet(nn.Module):
    """RF-KAN paper's matched backbone: widths 3-32-64-128-256, each operator + BN + ReLU + AvgPool(2), GAP, linear."""

    def __init__(self, op: str, n_classes: int, widths=(32, 64, 128, 256), internal_size: int = 112):
        super().__init__()
        self.internal_size = internal_size
        layers, c = [], 3
        for w in widths:
            conv = WavKANConv2d(c, w) if op == "wavkanconv" else RFKANConv2d(c, w)
            layers.append(nn.Sequential(conv, nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.AvgPool2d(2)))
            c = w
        self.stages = nn.Sequential(*layers)
        self.num_features = c
        self.head = nn.Linear(c, n_classes)

    def forward_features(self, x):
        if x.shape[-1] != self.internal_size:
            x = F.interpolate(x, size=self.internal_size, mode="bilinear", align_corners=False, antialias=True)
        return self.stages(x)

    def forward_head(self, x, pre_logits: bool = False):
        x = x.mean((2, 3))
        return x if pre_logits else self.head(x)

    def get_classifier(self):
        return self.head

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def make_wavelet_model(arch: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "wavkan_effb0":
        return _effb0(n_classes, pretrained)
    if arch in ("wavkan_vits", "hybkan_vits"):
        return _vit(n_classes, pretrained, hybrid=arch == "hybkan_vits")
    if arch in ("wavkanconv", "rfkan"):
        return SmallWaveletNet(arch, n_classes)
    raise ValueError(arch)
