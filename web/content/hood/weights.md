# Inside the weights

Every pretrained model starts from weights learned on ImageNet: 1.3 million everyday photos, almost none of them
diseased leaves. Training on our leaves changes those weights. This page looks at **where** they changed, **how much**,
and what the trained features can and cannot tell apart. Everything here comes from the models trained on all four
datasets unless stated otherwise. For ConvNeXt-Tiny this is the whole-photo run; the app now serves a retrain that also
saw single-leaf crops, which was not analysed here.

## How much each layer changed

![Relative weight change per layer, from the first to the last layer, for EfficientNet-B0, MobileNetV4-Small, ConvNeXt-Tiny and ViT-Small](/under-the-hood/weights-change-by-depth.png)

Each dot is one layer: the size of its change divided by the size of its starting weights, ‖W − W₀‖ / ‖W₀‖. The line
is a running average over 8 layers.

| Model | Change, first quarter of layers | Change, last quarter | Pattern |
|---|---|---|---|
| EfficientNet-B0 | 0.29 | 0.55 | Early layers kept, late layers rewritten |
| MobileNetV4-Small | 0.49 | 0.79 | Same, stronger: the smallest network has to change most |
| ConvNeXt-Tiny | 0.14 | 0.16 | Small, even change: trained at a 10× lower learning rate |
| ViT-Small | 0.61 | 0.60 | Even change, **including the first blocks** |

**Why the CNNs look like this.** The first layers of any image network detect edges, colours and simple textures,
which a leaf needs as much as a car does. The last layers combine those into object-specific features: ImageNet's
"dog ear" or "tyre tread" has to become "concentric brown ring" or "powdery white patch". So fine-tuning leaves the
start mostly alone and rewrites the end. This is textbook transfer learning, and our CNNs follow it.

**Why the ViT doesn't.** A transformer's first blocks already mix information across the whole image through
attention, so they are not generic edge detectors and have to adapt too. Its first layer, which turns 16 × 16 patches
into vectors, changed by a third (0.34). Its 12 blocks changed by about 0.6 each.

## How similar each stage still is to ImageNet

![Similarity of each stage's output to the ImageNet starting model, measured on PlantDoc photos, for four models](/under-the-hood/weights-cka-by-stage.png)

Weights can change while the layer's *behaviour* stays the same. So we also compare what each stage outputs, before and
after training, on the same PlantDoc photos (linear CKA: 1 = the same representation, 0 = unrelated).

- **The first stage still behaves like ImageNet** (0.80–0.94 similar in all four), even where its weights moved.
- **The late stages are the most rewritten:** 0.46 for EfficientNet-B0's last stage, 0.27 for ViT's last block, 0.55 for
  MobileNetV4's fourth block.
- **ConvNeXt replaces its third stage** (0.33): the 9-block stage that does most of its work. This happened on every
  dataset we trained it on.
- The final features (*out*) are 0.46–0.62 similar to ImageNet's: about half new.

## A transformer's first layer, after training

![Left: 64 of the ViT's first-layer patch filters after training. Right: the change from the ImageNet starting filters](/under-the-hood/vit-filters.png)

*Left: 64 of the ViT-Small patch filters after training (each a 16 × 16 colour pattern the network looks for).
Right: what training changed. The change is fine, speckled colour detail rather than new shapes: training
tuned the existing filters (by about a third of their size) rather than replacing them.*

## What the trained features can tell apart

Train a simple linear classifier ("probe") on a network's last features and see what it can read. This shows what
the network *knows*, whether or not it uses it.

| Feature set | PlantDoc disease, read by a probe | Crop |
|---|---|---|
| ImageNet, no training on leaves | 45.7% (mean of 7 networks) | — |
| Trained on lab photos only | 33.7–38.8% | — |
| Trained on lab + PlantDoc | 60.6% | — |
| **EfficientNet-B0, all four datasets** (the app) | 60.1% | 81.5% |
| **ConvNeXt-Tiny, all four datasets** | 68.3% | 89.1% |

1. **Lab-only training destroys useful knowledge.** ImageNet features already recognise field diseases better than
   features trained on lab photos alone. The lab photos teach the network to rely on the clean grey background and
   studio lighting, and it forgets what real leaves look like.
2. **Field data restores it.** With field photos in training, the probe reaches 60–68%.
3. **Diseases look alike across crops.** In features trained on lab photos, PlantDoc images of the *same disease on
   different crops* are more alike (cosine similarity 0.48) than images of the *same crop with different diseases*
   (0.23). That observation led to A12's symptom head.
4. **The rice photos carry their capture session.** The Paddy Doctor session a photo came from (rice variety and
   plant age) can be read at 96.5–98.5% from every served model's features, against 17–39% for the disease itself.
   Even untrained ImageNet features read the session at ~98%, so this is in the photos, not learned. It is why rice
   accuracy collapses on unseen sessions (Overview, section 4).
5. **Wavelet layers are used but don't help.** In the Wav-KAN models the wavelet terms carry a real share of the output
   (22–45%), yet accuracy stays within ±3 points of the plain models.

## Caveats

- One training seed per model; weight-change sizes also depend on learning rate and training length, so compare the
  **shape** across depth, not the absolute level, between models.
- Probes show what is *readable*, not what the classifier *uses*.
- The probe results for lab-only and lab + PlantDoc models come from the earlier study of 105 models; the served
  models' numbers come from the later run on 142 models.
