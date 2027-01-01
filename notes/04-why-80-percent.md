# 04. Why 80% on real photos?

**Question.** What do the wrongly diagnosed PlantDoc and cotton photos have in common?

**Code.** `scripts/explain_test_errors.py`, `scripts/error_sheets.py`. The app's "Why 80% on field photos?" page lists 24 examples.

## Results

- **The model behaves like a look-up.** The most similar training photo shows the disease it named in 97% of right
  answers and 80% of wrong ones.
- **Wrong photos lack a similar training photo of the true disease.** In the quarter of test photos with the least
  similar one, 39% are right. In the quarter with the most similar, 100% are.
- **Photo quality is not the reason.** For the same crop, right and wrong photos do not differ in clutter, size or how
  much of the frame the leaf fills.
- Of 124 wrong PlantDoc photos sorted by hand, 63 are look-alike diseases, 27 are the wrong crop, 22 could not be right
  (doubtful label or not a leaf photo) and 12 have too little detail.
- Naming the crop lifts accuracy from 80.3% to 83.9%.

## Limits

- **27 PlantDoc test photos are copies of training photos**, cropped or watermarked, that the duplicate check missed.
  Without them the score drops by 0.3 points. Another 13 are uncertain.
- The cotton photos come from one study and look alike, so expect lower accuracy on another farm.
