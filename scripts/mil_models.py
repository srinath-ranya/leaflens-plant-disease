"""Phase 7, experiment E2 (10 Dec 2026): attention multiple-instance learning (MIL) at native resolution.

The backbone runs on the whole photo at its own resolution (rice 640x480 instead of 224 px, so lesions are not shrunk
~2.9x). Every position of the last feature map is an instance (a patch; at stride 32 a 640x480 photo gives 20x15 = 300).
Gated attention (Ilse, Tomczak & Welling 2018, "Attention-based Deep Multiple Instance Learning") gives each patch a
weight from the photo label alone; the photo feature is the attention-weighted mean. No patch is given the photo's
label (Liu 2021: pushing the label down to every patch made results worse). The attention map is the weakly supervised
"indicative parts" map (scripts/mil_parts.py).

    model = make_mil_model("mil_efficientnet_b0", num_classes, pretrained=True)
    logits = model(x); logits, attn = model(x, return_attn=True)    # attn: (B, h, w), sums to 1 per photo
"""
from __future__ import annotations

import torch
import torch.nn as nn

MIL_ARCHS = {"mil_efficientnet_b0": "efficientnet_b0", "mil_convnext_tiny": "convnext_tiny"}


class AttnMIL(nn.Module):
    def __init__(self, backbone: str, num_classes: int, pretrained: bool = True, dim: int = 128, dropout: float = 0.25):
        super().__init__()
        import timm
        self.body = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        C = self.body.num_features
        self.V, self.U, self.w = nn.Linear(C, dim), nn.Linear(C, dim), nn.Linear(dim, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(C, num_classes)

    def forward(self, x, return_attn: bool = False):
        f = self.body(x)                                   # B, C, h, w
        B, C, h, w = f.shape
        t = f.flatten(2).transpose(1, 2)                   # B, N, C  (N = h*w patches)
        a = self.w(torch.tanh(self.V(t)) * torch.sigmoid(self.U(t))).squeeze(-1)
        a = a.float().softmax(1)
        z = torch.bmm(a.unsqueeze(1).to(t.dtype), t).squeeze(1)
        out = self.fc(self.drop(z))
        return (out, a.view(B, h, w)) if return_attn else out

    def new_parameters(self):
        return [*self.V.parameters(), *self.U.parameters(), *self.w.parameters(), *self.fc.parameters()]

    def get_classifier(self):
        return self.fc


def make_mil_model(arch: str, num_classes: int, pretrained: bool = True):
    return AttnMIL(MIL_ARCHS[arch], num_classes, pretrained)
