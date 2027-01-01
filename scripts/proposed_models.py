"""Proposed wavelet networks W8, W9, W10 (7 Dec 2026).

arch name                 design
------------------------  ----------------------------------------------------------------------------------------------
w8_dwt_effb0              W8. ImageNet EfficientNet-B0 with a Haar-DWT stem: the stride-2 stem conv and the stride-2
                          depthwise convs that open stages 1 and 2 run at stride 1 and are followed by the Haar LL band
                          (2x2 average), so downsampling is a wavelet low-pass instead of strided sampling. The image's
                          Haar DETAIL bands (LH, HL, HH at levels 1-3) feed a small conv branch added to the stage-2
                          output (40 ch, 28x28) with a learned scale that starts at 0.1, not 0 (design rule the
                          zero-initialised wavelet gates in the reproduced ViTs stayed closed).
w9_dwt_rfkan_fact_effb0   W9. W8 + an RF-KAN adapter (Morlet ridge filters, content-routed; scripts/wavelet_models.py)
                          as a residual after stage 4 (112 ch, 14x14), scale starting at 0.1, + a factorised
                          crop x symptom head: logit(c) = crop(f)[crop of c] + symptom(f)[symptom of c] + class(f)[c].
                          Symptoms pool classes across crops (SYMPTOM_GROUPS) so thin classes borrow evidence.
w10_dinov2b_wavkan_dt     W10. Self-supervised DINOv2 ViT-B/14 at 224 px (16x16 patches) + 64 "detail tokens": the
                          level-2 Haar detail bands of the image (9 ch, 56x56) are patch-embedded (7x7 patches -> 8x8)
                          and appended to the patch tokens, so the transformer has a path to lesion texture it cannot
                          skip. Classifier = Wav-KAN head (768 -> 64 -> C). The backbone trains at 0.05x the base
                          learning rate (param_groups), the new parts at 1x. Gradient checkpointing per block.
                          Deviation from the original W10 design: 64 detail tokens (level 2) instead of one per patch (256),
                          to keep the sequence at 321 tokens (1.25x ViT-B cost instead of 2x) on a Kaggle T4.

Proposed CNN/ViT networks, 7 Dec 2026; LP-FT / L2-SP are train.py options (--lp-epochs, --backbone-lr-mult, --l2sp):
dinov2s, dinov2b          A7 / A11. DINOv2 ViT-S/14 or ViT-B/14 (self-supervised) at 224 px + linear head;
                          gradient checkpointing per block (8 GB laptop GPU).
a8_leafgate_convnext_sessadv  A8. ImageNet ConvNeXt-T. Leaf gate: a 1x1 conv on the last feature map predicts a leaf
                          mask, supervised by an excess-green mask of the input (2g - r - b > 0.05; approximate, as in
                          the weight-space attribution); features are pooled inside the mask only. Session-adversarial:
                          a session classifier (Paddy Doctor variety + age, train.py --aux-csv) behind a gradient
                          reversal layer (lambda 0.3), so the shared features are pushed to NOT encode the session.
a9_mil_effb0              A9. ImageNet EfficientNet-B0 + lesion-patch (multiple-instance) head on the stage-4 map
                          (112 ch, 14x14): per-patch class scores, top-8 patches averaged per class, added to the usual
                          global head. The patch scores are a lesion heatmap.
a12_fact_effb0            A12. ImageNet EfficientNet-B0 + factorised crop x symptom head (as in W9).

All expose the timm interface used by train.py / evaluate.py: forward_features, forward_head, get_classifier.
Optional hooks read by train.py: param_groups(lr) (per-group learning rates). Factorised heads need the class names
(make_proposed_model(..., labels=...)).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from wavelet_models import RFKANConv2d, WavKANHead

PROPOSED_ARCHS = ("w8_dwt_effb0", "w9_dwt_rfkan_fact_effb0", "w10_dinov2b_wavkan_dt",
                  "dinov2s", "dinov2b", "a8_leafgate_convnext_sessadv", "a9_mil_effb0", "a12_fact_effb0")


# ------------------------------------------------------------------------------------------------ Haar wavelets
def haar(x: torch.Tensor):
    """One level of the 2-D Haar DWT. Returns LL (B,C,H/2,W/2) and the detail bands stacked (B,3C,H/2,W/2)."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    ll = (a + b + c + d) / 2
    lh, hl, hh = (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2
    return ll, torch.cat([lh, hl, hh], 1)


class HaarLow(nn.Module):
    """Downsampling by the Haar LL band, scaled to keep the activation range (= 2x2 average)."""

    def forward(self, x):
        return haar(x)[0] / 2


def detail_pyramid(x: torch.Tensor, levels: int = 3) -> list[torch.Tensor]:
    out = []
    for _ in range(levels):
        x, d = haar(x)
        x = x / 2
        out.append(d)
    return out                                                     # [(B,9,H/2), (B,9,H/4), (B,9,H/8)] for RGB


def conv_bn_act(ci, co, k=3, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True))


class DetailBranch(nn.Module):
    """Image Haar detail bands (levels 1-3) -> features at 1/8 resolution, c_out channels."""

    def __init__(self, c_out: int = 40, c_img: int = 3):
        super().__init__()
        d = 3 * c_img
        self.b1 = conv_bn_act(d, 24, 3, 2)                         # level 1 (1/2) -> 1/4
        self.b2 = conv_bn_act(24 + d, 40, 3, 2)                    # + level 2 (1/4) -> 1/8
        self.b3 = nn.Sequential(nn.Conv2d(40 + d, c_out, 1, bias=False), nn.BatchNorm2d(c_out))  # + level 3 (1/8)

    def forward(self, x):
        d1, d2, d3 = detail_pyramid(x, 3)
        y = self.b1(d1)
        y = self.b2(torch.cat([y, d2], 1))
        return self.b3(torch.cat([y, d3], 1))


# ------------------------------------------------------------------------------------- factorised crop x symptom
SYMPTOM_GROUPS = {   # disease part of the label -> shared symptom; anything not listed is its own symptom
    "rust": "rust", "common_rust": "rust",
    "bacterial_blight": "bacterial_blight", "bacterial_leaf_blight": "bacterial_blight",
    "leaf_blight": "leaf_blight", "northern_leaf_blight": "leaf_blight",
    "gray_leaf_spot": "leaf_spot", "septoria_leaf_spot": "leaf_spot", "target_spot": "leaf_spot", "brown_spot": "leaf_spot",
    "leaf_curl_virus": "curl_virus", "yellow_leaf_curl_virus": "curl_virus",
    "mosaic_virus": "virus_yellowing", "tungro": "virus_yellowing", "citrus_greening": "virus_yellowing",
}


def crop_symptom(label: str) -> tuple[str, str]:
    crop, _, disease = label.partition("__")
    return crop, SYMPTOM_GROUPS.get(disease, disease)


class FactorisedHead(nn.Module):
    def __init__(self, d_in: int, labels: list[str], drop: float = 0.2):
        super().__init__()
        cs = [crop_symptom(l) for l in labels]
        crops, syms = sorted({c for c, _ in cs}), sorted({s for _, s in cs})
        self.register_buffer("crop_idx", torch.tensor([crops.index(c) for c, _ in cs]))
        self.register_buffer("sym_idx", torch.tensor([syms.index(s) for _, s in cs]))
        self.crops, self.symptoms = crops, syms
        self.drop = nn.Dropout(drop)
        self.crop = nn.Linear(d_in, len(crops))
        self.symptom = nn.Linear(d_in, len(syms))
        self.cls = nn.Linear(d_in, len(labels))                    # residual class term (last nn.Linear: probes use it)

    def forward(self, f):
        f = self.drop(f)
        return self.crop(f)[:, self.crop_idx] + self.symptom(f)[:, self.sym_idx] + self.cls(f)


# ------------------------------------------------------------------------------------------------ W8 / W9
class DWTEffNet(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool, rfkan_adapter: bool = False, labels: list[str] | None = None):
        super().__init__()
        import timm
        m = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=n_classes)
        m.conv_stem.stride = (1, 1)
        m.conv_stem = nn.Sequential(m.conv_stem, HaarLow())
        for s in (1, 2):                                           # stages 1 and 2 open with a stride-2 depthwise conv
            blk = m.blocks[s][0]
            blk.conv_dw.stride = (1, 1)
            blk.conv_dw = nn.Sequential(blk.conv_dw, HaarLow())
        self.m = m
        self.detail = DetailBranch(m.blocks[2][-1].conv_pwl.out_channels)
        self.detail_scale = nn.Parameter(torch.tensor(0.1))
        self.adapter = None
        if rfkan_adapter:
            c = m.blocks[4][-1].conv_pwl.out_channels              # 112
            self.adapter = nn.Sequential(RFKANConv2d(c, c, k=5), nn.BatchNorm2d(c))
            self.adapter_scale = nn.Parameter(torch.tensor(0.1))
        if labels is not None:
            m.classifier = FactorisedHead(m.num_features, labels)
        self.num_features = m.num_features

    @property
    def blocks(self):
        return self.m.blocks

    def forward_features(self, x):
        m = self.m
        y = m.bn1(m.conv_stem(x))
        for i, stage in enumerate(m.blocks):
            y = stage(y)
            if i == 2:
                y = y + self.detail_scale * self.detail(x)
            if i == 4 and self.adapter is not None:
                y = y + self.adapter_scale * self.adapter(y)
        return m.bn2(m.conv_head(y))

    def forward_head(self, x, pre_logits: bool = False):
        return self.m.forward_head(x, pre_logits=pre_logits)

    def get_classifier(self):
        return self.m.get_classifier()

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


# ------------------------------------------------------------------------------------------------ W10
class DinoDetailTokens(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool, backbone_lr_mult: float = 0.05):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=pretrained, num_classes=0,
                                     img_size=224)
        d = self.vit.embed_dim
        self.detail_embed = nn.Conv2d(9, d, 7, 7)                  # level-2 details 56x56 -> 8x8 tokens
        self.detail_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.head = WavKANHead(d, n_classes)
        self.num_features = d
        self.lr_mult = backbone_lr_mult
        self.grad_ckpt = True

    @property
    def blocks(self):
        return self.vit.blocks

    def param_groups(self, lr: float):
        new = [p for n, p in self.named_parameters() if not n.startswith("vit.")]
        old = [p for n, p in self.named_parameters() if n.startswith("vit.")]
        return [{"params": old, "lr": lr * self.lr_mult}, {"params": new, "lr": lr}]

    def forward_features(self, x):
        v = self.vit
        t = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))         # cls + 256 patch tokens
        d2 = detail_pyramid(x, 2)[1]                                           # (B, 9, 56, 56)
        dt = self.detail_embed(d2).flatten(2).transpose(1, 2) + self.detail_pos
        t = torch.cat([t, dt.to(t.dtype)], 1)
        for blk in v.blocks:
            t = checkpoint(blk, t, use_reentrant=False) if (self.training and self.grad_ckpt) else blk(t)
        return v.norm(t)

    def forward_head(self, x, pre_logits: bool = False):
        f = x[:, 0]
        return f if pre_logits else self.head(f)

    def get_classifier(self):
        return self.head

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


# ------------------------------------------------------------------------------------------------ Part A
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoLinear(nn.Module):
    """A7 / A11: DINOv2 at 224 px with a linear head."""

    def __init__(self, name: str, n_classes: int, pretrained: bool):
        super().__init__()
        import timm
        self.vit = timm.create_model(name, pretrained=pretrained, num_classes=n_classes, img_size=224)
        self.vit.set_grad_checkpointing(True)
        self.num_features = self.vit.num_features

    @property
    def blocks(self):
        return self.vit.blocks

    def forward_features(self, x):
        return self.vit.forward_features(x)

    def forward_head(self, x, pre_logits: bool = False):
        return self.vit.forward_head(x, pre_logits=pre_logits)

    def get_classifier(self):
        return self.vit.get_classifier()

    def forward(self, x):
        return self.vit(x)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class LeafGateConvNeXt(nn.Module):
    """A8 (see module docstring). aux_loss(session) adds mask BCE (always) + adversarial session CE."""

    def __init__(self, n_classes: int, pretrained: bool, grl: float = 0.3, mask_w: float = 0.1):
        super().__init__()
        import timm
        self.m = timm.create_model("convnext_tiny", pretrained=pretrained, num_classes=n_classes)
        d = self.m.num_features
        self.mask_head = nn.Conv2d(d, 1, 1)
        self.session = None
        self.grl, self.mask_w = grl, mask_w
        self.num_features = d
        self._cache = {}

    def setup_aux(self, n_sessions: int):
        self.session = nn.Linear(self.num_features, n_sessions)

    def new_parameters(self):
        mods = [self.mask_head, self.m.get_classifier()] + ([self.session] if self.session is not None else [])
        return [p for mod in mods for p in mod.parameters()]

    @property
    def stages(self):
        return self.m.stages

    def forward_features(self, x):
        f = self.m.forward_features(x)                                  # (B, 768, 7, 7)
        logit = self.mask_head(f)
        if self.training:
            img = x.float() * STD.to(x.device) + MEAN.to(x.device)
            exg = 2 * img[:, 1] - img[:, 0] - img[:, 2]
            target = F.adaptive_avg_pool2d((exg > 0.05).float()[:, None], f.shape[-2:])
            self._cache = {"mask_logit": logit, "mask_target": target}
        w = torch.sigmoid(logit)
        return f * w / (w.mean((2, 3), keepdim=True) + 1e-4)          # mask-weighted: pooling then averages inside

    def forward_head(self, x, pre_logits: bool = False):
        p = x.mean((2, 3))
        p = self.m.head.norm(p[:, :, None, None]).flatten(1) if hasattr(self.m.head, "norm") else p
        if self.training:
            self._cache["pooled"] = p
        return p if pre_logits else self.m.head.fc(self.m.head.drop(p))

    def get_classifier(self):
        return self.m.get_classifier()

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def aux_loss(self, session):
        c = self._cache
        loss = self.mask_w * F.binary_cross_entropy_with_logits(c["mask_logit"].float(), c["mask_target"])
        if self.session is not None:
            ok = session >= 0
            if ok.any():
                z = self.session(_GradReverse.apply(c["pooled"], self.grl))
                loss = loss + F.cross_entropy(z[ok].float(), session[ok])
        return loss


class MILEffNet(nn.Module):
    """A9 (see module docstring)."""

    def __init__(self, n_classes: int, pretrained: bool, k: int = 8):
        super().__init__()
        import timm
        self.m = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=n_classes)
        c = self.m.blocks[4][-1].conv_pwl.out_channels                 # 112 at 14x14
        self.patch = nn.Sequential(nn.Conv2d(c, 256, 1), nn.SiLU(), nn.Conv2d(256, n_classes, 1))
        self.k = k
        self.num_features = self.m.num_features
        self._mid = None

    def new_parameters(self):
        return list(self.patch.parameters()) + list(self.m.get_classifier().parameters())

    @property
    def blocks(self):
        return self.m.blocks

    def forward_features(self, x):
        m = self.m
        y = m.bn1(m.conv_stem(x))
        for i, stage in enumerate(m.blocks):
            y = stage(y)
            if i == 4:
                self._mid = y
        return m.bn2(m.conv_head(y))

    def patch_scores(self, mid=None):
        return self.patch(self._mid if mid is None else mid)          # (B, C, 14, 14): lesion heatmap per class

    def forward_head(self, x, pre_logits: bool = False):
        g = self.m.forward_head(x, pre_logits=pre_logits)
        if pre_logits:
            return g
        s = self.patch_scores().flatten(2)                            # (B, C, 196)
        return g + s.topk(self.k, dim=2).values.mean(2)

    def get_classifier(self):
        return self.m.get_classifier()

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def make_proposed_model(arch: str, n_classes: int, pretrained: bool = True, labels: list[str] | None = None):
    if arch == "dinov2s":
        return DinoLinear("vit_small_patch14_dinov2.lvd142m", n_classes, pretrained)
    if arch == "dinov2b":
        return DinoLinear("vit_base_patch14_dinov2.lvd142m", n_classes, pretrained)
    if arch == "a8_leafgate_convnext_sessadv":
        return LeafGateConvNeXt(n_classes, pretrained)
    if arch == "a9_mil_effb0":
        return MILEffNet(n_classes, pretrained)
    if arch == "a12_fact_effb0":
        import timm
        m = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=n_classes)
        if labels is None:
            raise ValueError("a12 needs the class names (factorised head)")
        m.classifier = FactorisedHead(m.num_features, labels)
        return m
    if arch == "w8_dwt_effb0":
        return DWTEffNet(n_classes, pretrained)
    if arch == "w9_dwt_rfkan_fact_effb0":
        if labels is None:
            raise ValueError("w9 needs the class names (factorised head)")
        return DWTEffNet(n_classes, pretrained, rfkan_adapter=True, labels=labels)
    if arch == "w10_dinov2b_wavkan_dt":
        return DinoDetailTokens(n_classes, pretrained)
    raise ValueError(arch)
