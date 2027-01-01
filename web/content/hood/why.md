# Why 80% on field photos?

The app's model, **ConvNeXt-Tiny**, is right on **80.4%** of the 710 field test photos of the crops a visitor is likely to
photograph (514 PlantDoc photos and 196 cotton photos; rice is covered separately). That is 76.3% on PlantDoc and 91.3% on
cotton. When you name the crop, it is right on **84.1%**. This page explains where the other 20% go: what the model
actually learns, and what a wrongly diagnosed photo lacks compared with the photos it was trained on.

> **In short.** The model answers with the disease of the training photos that a new photo most resembles. When the
> training set has a photo like yours of the right disease, it is almost always right. When it doesn't, but it has a
> photo like yours of a *different* disease, it names that disease. Most wrong answers are field photos for which the
> training set holds no similar photo of the true disease, usually because two diseases look alike and each has only a
> few hundred field photos.

---

## 1. What the model learns

A network like ConvNeXt turns every photo into a list of 768 numbers, its *features*. Training arranges these numbers so
that photos of the same disease end up close together and photos of different diseases far apart. We can measure how
alike two photos look **to the model** by the similarity of their features: 1.0 means identical, around 0.5 means
unrelated.

Seen this way, the model behaves almost like a look-up of its most similar training photos:

| On the 710 field test photos | Right answers (571) | Wrong answers (139) |
|---|---|---|
| The single most similar training photo shows the disease the model named | 97% | 80% |
| More than half of the 10 most similar training photos show the disease the model named | 97% | 75% |

So a wrong answer is rarely a random slip. The photo really does look, to the model, more like training photos of the
disease it named than like any training photo of the true one. In 86% of wrong answers, more of the 10 most similar
training photos show the wrong disease than the true one, and in 88% the closest training photo of the *wrong* disease
is more similar than the closest training photo of the *right* one.

### What it learned from

For each disease the model saw about **700 lab photos** (PlantVillage: one leaf on a plain board) and about **250 field
photos** (PlantDoc photos and leaf crops, or cotton field photos). The lab photos teach very little about field photos.
For a typical field test photo, all 10 most similar training photos are field photos, and the closest lab photo of the
right disease is much less similar (0.83 for right answers, 0.40 for wrong ones) than the closest field photo (0.95).
In practice the model knows each disease in the field from its **few hundred field photos**, and that is what limits it.

---

## 2. What a wrong photo is missing

The difference between a right and a wrong answer is whether the training set contains a **field photo of the true
disease that looks like this one**:

| Similarity to the closest field training photo of the true disease | Test photos | Right |
|---|---|---|
| 0.97–1.00 | 178 | 100% |
| 0.92–0.97 | 177 | 98% |
| 0.75–0.92 | 177 | 85% |
| below 0.75 | 178 | **39%** |

(Each row is a quarter of the test photos.)

For right answers that closest photo has a median similarity of **0.95**; for wrong answers only **0.57**, about as
alike as two unrelated leaves. The closest training photo of the disease it wrongly named is clearly closer (median 0.77).

**What is not the reason.** We checked the obvious photo qualities. Within the same crop, right and wrong photos do not
differ in how much of the frame the leaf fills (p = 0.55), how cluttered the background is (p = 0.18), the image size
(p = 0.44) or the number of leaves in view (p = 0.46). Photos of some crops are simply easier (cotton photos are taken on a
white sheet), but a sharp, well-framed photo of a disease with no similar training photo is still likely to be wrong.

### Why the similar photo is missing

A hand sort of 124 wrong PlantDoc photos:

| What the photo lacks | Photos | Example |
|---|---|---|
| **Look-alike disease.** The symptoms are visible, but the few training photos of the true disease don't look like this, while some of a similar disease do | 63 | potato early vs late blight, tomato bacterial spot vs septoria, maize gray leaf spot vs northern leaf blight |
| **Wrong crop.** Tomato, potato and pepper leaves look alike; the closest training photos are of another crop | 27 | naming the crop in the app fixes about 6 in 10 |
| **No model could be right.** A slide, collage or drawing, or a label that the photo contradicts (8 PlantDoc test photos appear twice with different labels) | 22 | |
| **Symptom too small.** A small spot in a large photo covers a few pixels at the 224 px the model sees, or the original is 256 px or smaller | 12 | |

The diseases with the fewest similar field photos are the ones the model gets wrong most often:

| Disease | Field training photos | Lab training photos | Right on test |
|---|---|---|---|
| Tomato bacterial spot | 269 | 1,489 | 22% (of 23) |
| Tomato early blight | 206 | 700 | 47% (of 17) |
| Potato late blight | 252 | 700 | 50% (of 22) |
| Maize gray leaf spot | 98 | 359 | 57% (of 14) |
| Potato early blight | 335 | 700 | 58% (of 19) |
| Cotton leaf curl virus | 18 | 0 | 60% (of 5) |

Field photos of tomato bacterial spot are almost absent from public datasets, and the PlantDoc photos that do exist are
web images whose labels are sometimes doubtful.

---

## 3. How honest is the 80%?

- **Copies in the test set.** PlantDoc contains some web photos more than once, re-cropped or watermarked, which the
  duplicate check (pHash) missed. Checking every test photo against its most similar training photos by eye found **27
  PlantDoc test photos** whose copy was in training. Without them the score is **80.1%** (83.9% with the crop named), so
  the copies inflate it by about 0.3 points.
- **Cotton comes from one field study.** Its test photos are different leaves photographed the same way as the training
  photos. The 91% is likely optimistic for photos from another farm.
- **Small test set.** With 710 photos, differences of 1–2 points are within chance.

---

## 4. What the app now tells you

Every diagnosis shows **how close your photo is to the training photos**: the diseases of its 10 most similar training
photos, and how similar the closest training photo of the answer is. On the field test photos (thresholds chosen on
the validation photos):

| Closest training photo of the answer | Test photos | Right |
|---|---|---|
| **Close match** (similarity 0.95 or more) | 295 | 97% |
| **Similar** (0.90–0.95) | 115 | 85% |
| **Loose match** (0.80–0.90) | 117 | 75% |
| **Unlike the training photos** (below 0.80) | 183 | 54% |

When the 10 most similar training photos are split between two diseases, check both.

**What would raise the 80%:** several hundred more field photos per look-alike disease, from new farms and labelled by a
plant pathologist. More pixels (448 px), ensembles, a cleaner label audit and 1,492 extra potato field photos each moved
the score by about a point or less.

The tables below list 24 wrong answers. "True" and "Answer" show how similar the closest training photo of the true
disease, and of the disease the model named, is to the test photo: 1.0 is identical to the model, about 0.5 is unrelated.
