# Results

Accuracy on test photos that were not used for training or for choosing models (27 PlantDoc exceptions are
described in [note 04](notes/04-why-80-percent.md)). One training run (seed) per model unless stated. With 514
PlantDoc test photos, each PlantDoc score is accurate to about ±4 points.

## 1. The six models in the app

Trained on PlantVillage, PlantDoc, Paddy Doctor and cotton together: 52 classes. ConvNeXt-Tiny was also trained on 6,267
single leaves cut from PlantDoc training photos.

| Model | PlantVillage (lab, 10,869) | PlantDoc (514) | Rice, unseen sessions (2,130) | Cotton (196) |
| --- | --- | --- | --- | --- |
| **ConvNeXt-Tiny** (default) | 99.5% | **75.9%** | 45.1% | 91.8% |
| EfficientNet-B0 | 99.7% | 68.5% | 46.1% | 90.8% |
| EfficientNet-B0, crop and symptom head | 99.6% | 66.5% | 45.2% | 92.9% |
| EfficientNet-B0, Wav-KAN head | 99.6% | 65.6% | 42.7% | 91.3% |
| MobileNetV3-Large | 99.2% | 62.8% | 43.8% | 91.3% |
| MobileNetV4-Small | 99.4% | 60.3% | 43.4% | 92.9% |

- **Cotton looks better than it is.** 158 of the 196 test photos are healthy. ConvNeXt-Tiny gets 26 of the 38 diseased
  ones right.
- **Rice is uncertain.** The 2,130 photos come from 33 sessions. Resampling whole sessions gives ConvNeXt-Tiny a 95%
  range of 28-62%.

## 2. PlantDoc and cotton together (710 photos, default model)

| | Right |
| --- | --- |
| Photo only | 80.3% |
| The user names the crop | 83.9% |
| The right disease is among the two shown (crop named, look-alike card) | 89.9% |

The app's explanation page shows 80.4% and 84.1%. Those come from a later run on full-size photos.

## 3. Lab training does not carry over to real photos

Seven models, same test photos. "Lab only" models never saw a real-world photo.

| Model | PlantDoc, trained on lab photos only | PlantDoc, 1,801 PlantDoc photos added |
| --- | --- | --- |
| ConvNeXt-Tiny | 30.2% | 73.5% |
| ResNet-50 | 25.1% | 69.8% |
| EfficientNet-B0 | 20.2% | 68.9% |
| MobileNetV3-Large | 22.6% | 67.3% |
| ResNet-34 | 21.6% | 65.0% |
| MobileNetV4-Small | 17.1% | 63.8% |
| ViT-Small/16 | 11.5% | 58.0% |

All of them score 99.5-99.8% on lab photos either way.

## 4. Rice: the split decides the score

Trained and tested on Paddy Doctor only.

| Model | Near-copies removed, same sessions in training | Whole sessions held out |
| --- | --- | --- |
| ConvNeXt-Tiny | 97.6% | 52.3% |
| EfficientNet-B0 | 96.9% | 41.1% |
| ResNet-50 | 96.3% | 44.9% |
| MobileNetV3-Large | 95.9% | 42.7% |
| ViT-Small/16 | 94.8% | 41.2% |
| ResNet-34 | 93.2% | 45.0% |
| MobileNetV4-Small | 92.7% | 38.0% |

Best rice result: ConvNeXt-Tiny at 640 x 480 with attention pooling, **58.9%** on unseen sessions. It is not in the app.

## 5. Is the confidence honest?

Calibration error for EfficientNet-B0: the gap between stated confidence and real accuracy (0 is perfect).

| Test photos | Before | After calibration |
| --- | --- | --- |
| All | 0.081 | 0.011 |
| Rice | 0.228 | 0.063 |
| PlantDoc | 0.063 | 0.099 (worse: only 257 photos to fit on) |

The default model's "Confident" answers on PlantDoc are right 92% of the time.

"Not a leaf we studied" check: catches 97% of everyday objects and 78% of mango leaves, a crop no model was trained on. It
wrongly flags about 5% of real test leaves.
