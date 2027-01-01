# 01. Do duplicate photos inflate PlantVillage scores?

**Question.** PlantVillage has several photos of many leaves. If one is in training and another in test, is the famous
99% real?

**Code.** `scripts/leakage_check.py`, `scripts/analyse_datasets.py`, `scripts/run_leakage_grid.sh`, `scripts/compare_runs.py`.

## What we did

- Found copies with image hashes, and photos of the same leaf with DINOv2 image features.
- Trained seven models on the data as it is, with near-copies removed, and with every leaf kept on one side of the split.
- Repeated two models with three seeds.

## Results

- In a random split, 20.9% of test photos show a leaf that is also in training. Splitting by leaf cuts this to 0.09%.
- Hashes alone miss almost all of them: 20.8% remain after grouping by hash.
- Models make about five times fewer mistakes on those leaked photos (0.085% against 0.450% errors).
- The overall score hardly moves. No change was consistent, and differences between seeds (0.1-0.26 points) were larger.

## Limits

The score is so close to 100% that there is little room to see an effect. The bigger problem is that lab photos are too
easy ([note 02](02-lab-to-field.md)).
