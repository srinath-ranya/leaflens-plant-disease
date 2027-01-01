# Architectures

Nine networks share one input (a 224 × 224 photo) and one output (scores for 52 classes); the app offers six of them
(ViT-Small and the two from-scratch KAN networks are described here as results only). They differ in how they get
from one to the other. The diagrams share one visual language, so they can be compared directly:

- a **slab** is a feature map: its height and depth show the image size at that point (224 → 7 pixels), its
  **thickness** the number of channels, so you can watch each network shrink the picture while it adds features;
- slabs get **darker with depth**; the photo slab carries a leaf;
- a **column of bars** is a pooled feature vector, the **bar chart** at the end the scores for the 52 classes;
- **fans of lines** are fully connected layers; **wavy lines** are KAN connections, each one a learned wavelet.

Block counts and channel numbers are read from the trained models.

| Family | Models | Core idea | Built-in assumption |
|---|---|---|---|
| Convolutional (CNN) | EfficientNet-B0, ConvNeXt-Tiny, MobileNetV3/V4, A12, Wav-KAN head | Small filters slide over the image; deeper layers see larger areas | Nearby pixels belong together (locality) |
| Transformer | ViT-Small | The image is cut into 196 patches that all exchange information | None: it has to learn locality from data |
| Kolmogorov–Arnold (KAN) | WavKAN-Conv, RF-KAN | Each connection is a learned *function* (built from wavelets), not a single weight | Lesions are textures that wavelets describe well |

---

## EfficientNet-B0: the app model

![EfficientNet-B0: stem, seven stages of MBConv blocks from 112×112 down to 7×7, a 1×1 convolution to 1,280 channels, pooling and the 52-class layer](/under-the-hood/arch-efficientnet-b0.svg)

**4.1M parameters · 16 MB.** Width, depth and resolution are scaled together (*compound scaling*), which gives the
best accuracy for its size. Each MBConv block expands the channels six-fold, filters each channel separately
(depthwise convolution, cheap) and re-weights channels with *squeeze-and-excitation*: a tiny gate that asks "which
features matter for this image?". The last layer is a straight average over the 7 × 7 map, so the heatmap the app shows
is exact for this model.

## ConvNeXt-Tiny: the most accurate, and the safety check

![ConvNeXt-Tiny: a 4×4 patchify stem, four stages of 3, 3, 9 and 3 blocks from 96 to 768 channels, pooling and the 52-class layer](/under-the-hood/arch-convnext-tiny.svg)

**27.9M parameters · 112 MB.** A ResNet modernised with ideas from transformers: a patchify stem, large 7 × 7
depthwise filters, LayerNorm and GELU, and few activation functions. It is the best on field photos (PlantDoc 75.9%).
Its features also separate unseen crops best, so the app uses it for the "not a leaf we studied" check on every
request. Stage 3 holds 9 of its 18 blocks, and training rewrote that stage most (see
[Inside the weights](/under-the-hood/weights)).

## MobileNetV3-Large and MobileNetV4-Small: built for phones

![MobileNetV3-Large: stem, six stages of bottleneck blocks, 1×1 convolution to 960 channels, pooling, a 1×1 layer to 1,280 and the classifier](/under-the-hood/arch-mobilenetv3-large.svg)

![MobileNetV4-Small: stem, two plain convolution stages, two stages of universal inverted bottleneck blocks, 1×1 convolution to 960, pooling, 1×1 to 1,280 and the classifier](/under-the-hood/arch-mobilenetv4-small.svg)

**4.3M and 2.6M parameters · 17 and 10 MB.** Both layouts were found by automated architecture search for fast phone
inference. V4's *universal inverted bottleneck* can add a depthwise filter before and after the expansion, which
suits different phone chips. After pooling, both pass the features through one more layer with an activation, so a
class-activation heatmap is **not** defined for them; the app shows no heatmap for these two.

## ViT-Small: the transformer (not in the app)

![ViT-Small: the photo is cut into 196 patches of 16×16 pixels, a class token is added, 12 transformer blocks with 6-head attention and an MLP, and the class token feeds the 52-class layer](/under-the-hood/arch-vit-small.svg)

**21.7M parameters · 87 MB.** Every patch can attend to every other patch from the very first block, so the network
sees the whole leaf at once. The cost: it has no built-in notion that neighbouring pixels belong together, so it needs
more data to learn it. Here it is the weakest pretrained model on field photos (44.7%), though it is near-perfect on lab
photos. Its heatmap comes from the patch tokens and is approximate.

## A12: our proposal, a crop × symptom head

![A12: the EfficientNet-B0 backbone feeds three linear heads, for 16 crops, 24 symptoms and 52 classes, whose scores are added](/under-the-hood/arch-a12.svg)

**4.1M parameters · 17 MB.** The same backbone as the app model, with a different last layer. A class's score is
*crop score + symptom score + class score*. The 52 classes share 24 symptoms (late blight on potato and tomato, rust
on maize and apple, and so on), so a rare class can borrow evidence from the same symptom on other crops. Result:
the best cotton macro-F1 (78.7) and joint-best cotton accuracy (92.9%, with MobileNetV4), 1–2 points behind the app model on PlantDoc and rice, within
the noise.

## EfficientNet-B0 + Wav-KAN head

![The EfficientNet-B0 backbone feeds two Wav-KAN layers, 1,280 to 64 to 52, where each connection is a learned wavelet function](/under-the-hood/arch-wavkan-head.svg)

**4.4M parameters · 17 MB.** A reproduction of Wav-KAN (Bozorgasl & Chen, 2024). The usual linear classifier is
replaced by a two-layer Kolmogorov–Arnold network: each connection carries its own small function, a wavelet with
learned position and width, plus a smooth SiLU path. It matches the plain head within about 3 points. Because the
head is non-linear, there is no heatmap.

## WavKAN-Conv and RF-KAN: wavelet networks from scratch (not in the app)

![A from-scratch wavelet network: the photo is resized to 112×112, then four wavelet KAN convolution layers with 32, 64, 128 and 256 channels, each followed by pooling, then the 52-class layer](/under-the-hood/arch-kan-from-scratch.svg)

**2.0M and 0.36M parameters · 8 and 1.7 MB.** Reproductions of wavelet-KAN convolutions (Drokin 2024; Azam & Akhtar
2024) and of RF-KAN's oriented-wavelet filters (Mereu et al. 2026), on the papers' small 4-layer backbone and trained
**without ImageNet pretraining**. They reach 93–96% on lab photos but only 28–36% on PlantDoc. The lesson is about
pretraining, not wavelets: the same wavelet ideas on a pretrained backbone (above) do as well as a plain head. They were
in the app as research exhibits until 9 Dec 2026, when they and ViT-Small were removed as the
three weakest on field photos.

---

**Sources:** block counts and shapes from `timm` model definitions (EfficientNet-B0, ConvNeXt-Tiny, MobileNetV3-Large,
MobileNetV4-Conv-Small, ViT-Small/16) and from this project's `scripts/wavelet_models.py` and
`scripts/proposed_models.py`. Parameter counts include the 52-class head.
