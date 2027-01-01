# 03. Rice: recognising the disease or the photo session?

**Question.** Published rice scores on Paddy Doctor are well above 90%. Do they hold for a new field on a new day?

**Code.** `scripts/analyse_datasets.py`, `scripts/mil_models.py`, `scripts/eval_rice_routing.py`.

## What we did

Photos in Paddy Doctor were taken in bursts. We treated each rice variety and plant age as one session and kept whole
sessions out of training. We compared that with a split that only removes near-copies.

## Results

- Same sessions in training and test: **93-98%**. Whole sessions held out: **38-52%**.
- The session can be read from the image features with about 98% accuracy, so models can lean on the scene.
- Resolution helps. ConvNeXt-Tiny goes from 52.3% at 224 px to **58.9%** at 640 x 480 with attention pooling.
- Sending rice photos to that model lifts accuracy on all field photos from 53.2% to 62.9%, compared with
  EfficientNet-B0 alone. It is not in the app.

## Limits

- Variety and age stand in for the session; the dataset does not record it.
- Some diseases mostly occur at one growth stage, so part of the drop may be real difficulty rather than memorised scenes.
- In the app, rice blast is right only 7% of the time and bacterial leaf streak 3%. Don't rely on rice answers.
