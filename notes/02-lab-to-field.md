# 02. Do lab-trained models work on real photos?

**Question.** How far does a model trained on PlantVillage fall on real-world photos, and what brings it back?

**Code.** `scripts/train.py`, `scripts/evaluate.py`.

## Results

- Trained on lab photos only, seven models score 99.5-99.8% on lab photos and **12-30% on PlantDoc**.
- Adding 1,801 PlantDoc photos to training lifts them to **58-74%**. Lab accuracy does not change.
- With the same training recipe, MobileNetV4-Small goes from 19.1% to 63.8%. The gain comes from the photos, not the recipe.
- Simple image statistics such as colour and sharpness tell lab and field photos apart every time.

The table is in [RESULTS.md](../RESULTS.md), section 3.

## Limits

- PlantDoc's own split has near-copies across training and test (5.9%), so we made a new one. Scores are not directly
  comparable with papers that use the original split.
- PlantDoc has doubtful labels: 35 pairs of near-identical photos carry different labels.
