# Under the Hood

How the models behind LeafLens were built: the data, the networks, how they were trained, what they learned and how
far you can trust them. All numbers are on **held-out test images** that no model saw during training or model selection.
Diagrams of each network are under [Architectures](/under-the-hood/architectures); what training did to the weights is
under [Inside the weights](/under-the-hood/weights).

> **In short.** Every model is almost perfect on lab photos (93–99.7%) and much weaker on real field photos (35–54%).
> The field number is the honest one. The app's default is the most accurate model, **ConvNeXt-Tiny**: 80% on PlantDoc
> and cotton field photos (84% when you name the crop), against 75% for EfficientNet-B0. Its confidence is calibrated, a
> second check tells you when a photo is not a leaf we studied, and [Why 80%?](/under-the-hood/why) explains the errors.

---

## 1. The data

Four public datasets, merged into one set of **52 classes**: 38 from PlantVillage, 10 rice classes from Paddy Doctor
and 4 cotton classes. 68,264 images in total.

| Source | Photos | Classes | Train | Validation | Test |
|---|---|---|---|---|---|
| PlantVillage | Lab: one leaf on a plain background | 38 (14 crops) | 37,998 | 5,438 | 10,869 |
| PlantDoc | Field and web photos | 28 (13 crops) | 1,801 | 257 | 514 |
| Paddy Doctor | Field photos of rice | 10 | 7,225 | 1,052 | 2,130 |
| Cotton (Mendeley) | Field photos of cotton | 4 | 685 | 99 | 196 |

**Lab vs field.** PlantVillage is 80% of the images but only lab photos. Twelve plain image statistics (colour,
brightness, sharpness) tell a lab photo from a field photo with 100% accuracy, so a model trained on lab photos alone
can do well for the wrong reasons.

**Splits that don't leak.** In a random split, **20.9%** of PlantVillage test images have the *same leaf*,
re-photographed, in the training set. Models make 5.3× fewer mistakes on those images. We split by leaf instead (leaves
matched with DINOv2 image embeddings), which leaves 0.09%. Other sources got the same treatment:
- **Paddy Doctor:** split by capture session, because 94% of its images have a near-identical twin from the same scene.
- **PlantDoc:** its official split has 5.9% duplicate images, so we used our own split, with no duplicates.
- **Cotton:** split so that no near-duplicate crosses train and test.

## 2. The models

Nine networks were trained on the same data and classes (the app's ConvNeXt also on single-leaf crops, see section 4). **Six are in the app**: ViT-Small, WavKAN-Conv and
RF-KAN, the three weakest on field photos (35–45% vs 50–54%), were removed on 9 Dec 2026 and are kept here as results.
Parameter counts include the 52-class head.

| Model | Type | Parameters | File size | What it is |
|---|---|---|---|---|
| **EfficientNet-B0** (smaller option) | CNN | 4.1M | 16 MB | Compound-scaled mobile network; the best accuracy for its size |
| **ConvNeXt-Tiny** (app default, most accurate) | CNN | 27.9M | 112 MB | Modernised ResNet; also runs the "not a leaf we studied" check and checks each leaf in *Each leaf* mode |
| MobileNetV4-Small | CNN | 2.6M | 10 MB | The smallest network |
| MobileNetV3-Large | CNN | 4.3M | 17 MB | The original mobile baseline |
| ViT-Small/16 *(not in the app)* | Transformer | 21.7M | 87 MB | Vision transformer: the image as 196 patches |
| A12 | CNN | 4.1M | 17 MB | EfficientNet-B0 with a crop × symptom head (our proposal) |
| EffB0 + Wav-KAN head | CNN + KAN | 4.4M | 17 MB | Classifier made of learnable wavelet functions (Bozorgasl & Chen 2024) |
| WavKAN-Conv *(not in the app)* | KAN | 2.0M | 8 MB | Wavelet KAN convolutions, trained from scratch (research) |
| RF-KAN *(not in the app)* | KAN | 0.36M | 1.7 MB | Oriented wavelet filters (Mereu et al. 2026), trained from scratch (research) |

**A12's head.** It scores a class as *crop + symptom + class-specific*. A rare disease on one crop can borrow evidence
from the same symptom on other crops, e.g. "late blight" on potato and tomato.

## 3. How they were trained

The same recipe for every model, so differences come from the architecture:

- **Starting point:** ImageNet-pretrained weights, except the two from-scratch KAN networks.
- **Optimiser:** AdamW, learning rate 1e-3 (1e-4 for ConvNeXt, which was unstable at 1e-3), weight decay 0.05, one-cycle schedule.
- **Length:** up to 15 epochs, batch 64, 224 × 224 px, mixed precision, on one laptop GPU (RTX 4060, 8 GB): 28–96 minutes per model.
- **Balance:** each class sampled equally often, and field photos twice as often as lab photos.
- **Augmentation:** strong, to look like real photos: random crops (35–100% of the image), flips, rotation ±30°, colour jitter, blur and random erasing.
- **Label smoothing:** 0.1, so the model is never told to be 100% sure.
- **Model selection:** we keep the epoch with the best **field** validation score (macro-F1 on 1,408 field photos), not the best overall score. Lab accuracy saturates early; field accuracy is what we care about.

## 4. Results

![Test accuracy on lab photos versus field photos for the nine models](/under-the-hood/lab-vs-field.png)

The app's ConvNeXt-Tiny was also trained on 6,267 single-leaf crops cut from PlantDoc
training photos, so it can check each leaf found in a photo (see section 8); the other models saw whole photos only.

| Model | Lab (PlantVillage) | PlantDoc | Paddy (rice) | Cotton | All field photos |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | 99.5% | **75.9%** | 45.1% | 91.8% | **53.9%** |
| EfficientNet-B0 | 99.7% | 68.5% | **46.1%** | 90.8% | 53.2% |
| A12 | 99.6% | 66.5% | 45.2% | **92.9%** | 52.4% |
| MobileNetV3-Large | 99.2% | 62.8% | 43.9% | 91.3% | 50.6% |
| EffB0 + Wav-KAN head | 99.6% | 65.6% | 42.7% | 91.3% | 50.2% |
| MobileNetV4-Small | 99.4% | 60.3% | 43.4% | **92.9%** | 49.9% |
| ViT-Small | 99.5% | 57.4% | 37.5% | 89.8% | 44.7% |
| RF-KAN | 96.4% | 35.6% | 41.0% | 88.8% | 43.4% |
| WavKAN-Conv | 93.5% | 28.4% | 33.8% | 71.9% | 35.5% |

How to read this:
- **PlantDoc is the fairest field test:** mixed crops, real backgrounds, our leak-free split. It has only 514 test
  images, so each number is ±4 points; differences under about 8 points need a paired test before they mean anything.
- **Rice (Paddy Doctor) is hard by design.** We test on capture sessions the model never saw. With the usual split,
  where near-identical frames land in both train and test, the same models score 93–98%. That 45–56 point gap is
  memorised scenes, not disease recognition.
- **Cotton** is mostly healthy leaves (158 of 196 test images), so per-disease numbers are shaky.

## 5. Can you trust the confidence?

A raw network is badly calibrated. On lab photos it said 90% while being right 99.7% of the time (label smoothing does
that). On rice it said 69% while being right 46% of the time. We fix this with **temperature scaling** per
*(predicted crop, lab or field photo)*. A small detector, right 99.8% of the time, decides whether a photo is lab or field.

| EfficientNet-B0, calibration error (0 = perfect) | Before | After |
|---|---|---|
| All test images | 0.081 | **0.011** |
| Lab photos | 0.103 | 0.001 |
| Rice | 0.228 | 0.063 |
| Cotton | 0.054 | 0.036 |
| PlantDoc | 0.063 | 0.099 (worse) |

PlantDoc gets slightly worse: there are only 257 PlantDoc validation images to fit on. We report it rather than hide it.

**What the verdicts mean** (EfficientNet-B0, all test images):

| Verdict | Calibrated confidence | Share of images | Right |
|---|---|---|---|
| Confident | ≥ 80% | 81.5% | 99.3% |
| Likely | 50–80% | 9.9% | 63.7% |
| Not sure | < 50% | 8.6% | 33.6% |

On PlantDoc field photos alone, "Confident" answers are right 85% of the time.

## 6. Knowing what it doesn't know

A classifier always picks one of its 52 classes, even for a photo of a cat. Before answering, LeafLens compares the
photo's features with those of training images: how far is the 10th-closest one? If the photo is further away than
95% of real validation leaves of the same crop and photo type, the app says **"Not a leaf we studied"**. A crop's limit is
never stricter than 0.6 × the limit for all photos of that type: cotton's validation photos are near-copies of its
training photos, so its own limit rejected 7.7% of real cotton test photos (now 1.5%).

| Checked by | Everyday objects caught | Mango leaves caught (a crop we never trained on) | Real test leaves wrongly flagged |
|---|---|---|---|
| EfficientNet-B0 | 85% | 49% | 5.1% |
| **ConvNeXt-Tiny** (used for every request) | **97%** | **78%** | 4.8% |

ConvNeXt's features separate unseen crops far better, so its check gates every prediction, whichever model you pick.

### All nine models: calibration and the out-of-scope check

Each model's *own* numbers, test set, before the 0.6 floor (ConvNeXt with the floor: 97%, 78%, 4.8%). In the app, the
out-of-scope decision always comes from ConvNeXt-Tiny.

| Model | Calibration error, all (before → after) | PlantDoc (before → after) | Everyday objects caught | Mango leaves caught | Real leaves wrongly flagged | PlantDoc "Confident": share, right |
|---|---|---|---|---|---|---|
| ConvNeXt-Tiny | 0.088 → 0.022 | 0.080 → 0.051 | **97%** | **79%** | 6.1% | 63%, 92% |
| EfficientNet-B0 | 0.081 → 0.011 | 0.063 → 0.099 | 85% | 49% | 5.1% | 22%, 85% |
| A12 | 0.075 → 0.010 | 0.071 → 0.068 | 76% | 49% | 5.1% | 28%, 82% |
| MobileNetV3-Large | 0.080 → 0.013 | 0.067 → 0.086 | 81% | 66% | 5.7% | 29%, 83% |
| EffB0 + Wav-KAN head | 0.095 → 0.018 | 0.084 → 0.061 | 66% | 47% | 5.9% | 20%, 83% |
| MobileNetV4-Small | 0.085 → 0.008 | 0.064 → 0.059 | 67% | 74% | 6.5% | 29%, 86% |
| ViT-Small | 0.085 → 0.018 | 0.058 → 0.069 | 74% | 74% | 5.8% | 17%, 86% |
| RF-KAN | 0.073 → 0.010 | 0.073 → 0.072 | 49% | 71% | 5.4% | 10%, 71% |
| WavKAN-Conv | 0.081 → 0.015 | 0.122 → 0.110 | 64% | 79% | 5.6% | 8%, 61% |

Everyday objects: 1,500 Imagenette photos; mango: 1,500 leaves of a crop no model was trained on.

## 7. What the models learned

Heatmaps (Grad-CAM) on PlantDoc test photos show the models looking mostly at the leaf and its lesions, not the
background. The app draws the same heatmap for every photo you check.

- **Lab training alone does not transfer.** Models trained only on PlantVillage score 99.5–99.8% on lab photos but
  **12–26% on PlantDoc**. Adding just 1,801 field photos lifts the same recipe from 19% to 64%, with lab accuracy
  unchanged. This is the single largest effect in the project.
- **Lab training erases field knowledge.** A simple probe on *untrained* ImageNet features recognises PlantDoc diseases
  at 46%; after training on lab photos only, 34–39%. Training on lab + field photos raises it to 61%.
- **Field features group by symptom, not crop.** On field photos, images of the same disease are more alike inside the
  network (similarity 0.48) than images of the same crop (0.23). That is why A12's symptom head made sense.
- **Rice photos carry their capture session.** The session a Paddy photo came from can be read from the network's
  features with ~98% accuracy, even before training. Much of what rice models "learn" is the scene, not the disease.
- **Mistakes are mostly near-misses.** On PlantDoc, EfficientNet-B0 gets the crop right 84% of the time and healthy vs
  diseased right 95% of the time. Its typical errors are look-alike diseases: tomato bacterial spot vs septoria, maize
  northern leaf blight vs gray leaf spot, and potato vs tomato late blight.
- **Wavelet networks** (the KAN reproductions) use their wavelets, but gain no accuracy (±3 points). Trained from
  scratch, they lose 30–40 points on field photos: ImageNet pretraining matters more than the layer type.

## 8. The case for the app's two models

- **EfficientNet-B0 is the small option:**
  - Second best on field photos (53.2%), 0.7 points behind ConvNeXt, and the best on rice (46.1%).
  - 7× smaller (16 MB, 4.1M parameters), small enough to run in a phone browser.
  - Well calibrated after temperature scaling (error 0.011 over all test images).
- **ConvNeXt-Tiny is the default, the safety check and the leaf checker:**
  - The best on PlantDoc (75.9%) and on all field photos together (53.9%).
  - Catches 97% of non-leaves and 79% of unseen crops.
  - In *Each leaf* mode a small detector (SSDLite, MobileNetV3) finds the leaves and ConvNeXt checks each one.
    On real field photos with marked leaves, it names 77% of the found leaves correctly; the detector finds about
    two thirds of the leaves (recall 68%). The leaf crops cost 3.5 points on rice (48.6% → 45.1%) and gained
    2.5 on PlantDoc (73.4% → 75.9%) against the ConvNeXt trained on whole photos only.
- **Nothing beat them.** We tested 11 proposals: better fine-tuning, factorised heads, DINOv2 backbones, wavelet stems
  and heads. Only one prediction was partly met (a wavelet stem, on cotton). The best proposal, DINOv2-B with detail
  tokens, reached 70.8% on PlantDoc, still below ConvNeXt.

## 9. Limitations

- **Single training seed;** PlantDoc and cotton test sets are small (±4 and ±20 points per class).
- **Field accuracy is ~50–54%, not 99%.** Treat the app as a second opinion, and read the confidence and verdict.
- **Grad-CAM shows where the network looks, not why;** probes show what is *readable* from features, not what is used.
- **Only the crops and diseases listed on the About page are covered.**
- **Data licences:**
  - PlantVillage (Kaggle copy): CC BY-NC-SA 4.0, so this app is non-commercial.
  - PlantDoc and cotton: CC BY 4.0.
  - Paddy Doctor: its terms are unconfirmed, so its images are not shown in the app.
