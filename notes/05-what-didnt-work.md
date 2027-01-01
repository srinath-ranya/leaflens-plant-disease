# 05. What didn't work

"Field" means PlantDoc and cotton unless rice is mentioned.

| Idea | Result |
| --- | --- |
| Whole photo plus three automatically cut lesion crops | 49.2% on all field photos including rice, against 53.2% without |
| One model for all crops with rice at higher resolution | 47.6% against 53.2%; mixed image sizes made training unstable |
| ConvNeXt-Tiny at 448 px instead of 224 px | 79.6% against 80.3%: no gain |
| Averaging all six models | 76.9%, below ConvNeXt-Tiny alone (80.3%) |
| Letting single leaves vote with the whole photo | 80.3%: no change |
| Extra training on look-alike diseases | 77.2% against 80.3%: worse |
| Cleaning doubtful labels and adding 1,492 potato field photos | 84.5% against 83.9% with the crop named: within chance |
| Wavelet and KAN layers with pretrained weights | Within about 3 points of the plain models |
| Wavelet networks trained from scratch | 28-40% on PlantDoc |
| Eleven redesigned heads, fine-tuning schemes and DINOv2 models | None clearly beat the plain models |

**What did work:** adding real photos, splitting by leaf and by session, a better default model, asking for the crop, and
showing the look-alike disease next to the answer.

**What we would try next:** several hundred new field photos for each look-alike disease, from several farms and labelled
by a plant pathologist.
