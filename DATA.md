# Data sources

No dataset photos are in this repository or in the release. Download each one from its source and follow its terms. Licences were checked
in December 2026; check the source again before you use the data.

## Used for training and testing

| Dataset | Photos | Setting | Source | Licence |
| --- | --- | --- | --- | --- |
| PlantVillage, 38 classes, colour | 54,305 | Lab | [Kaggle copy](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) | CC BY-NC-SA 4.0 (the authors' [own release](https://huggingface.co/datasets/mohanty/PlantVillage) is CC BY-SA 3.0) |
| PlantDoc | 2,572 | Web photos, real backgrounds | [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) | CC BY 4.0 |
| PlantDoc leaf boxes (detection release) | 2,582 | Same | [GitHub](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) | CC BY 4.0 |
| Paddy Doctor (rice) | 10,407 | Field, India | [IEEE DataPort, doi:10.21227/hz4v-af08](https://doi.org/10.21227/hz4v-af08) | CC BY 4.0 there. We used the [Kaggle competition copy](https://www.kaggle.com/competitions/paddy-disease-classification), whose terms we could not confirm |
| Cotton leaf disease with severity levels, v3 | 980 | Field | [Mendeley Data, doi:10.17632/74jsdxtmx2.3](https://doi.org/10.17632/74jsdxtmx2.3) | CC BY 4.0 |

PlantVillage with 15 classes ([Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease), no licence stated) was
used only in the duplicate-photo study. [MangoLeafBD](https://doi.org/10.17632/hxsnvwty3r.1) and
[Imagenette](https://github.com/fastai/imagenette) were used only to test the "not a leaf we studied"
check.

PlantDoc's photos were collected from the web and some carry watermarks, so their original owners may have rights that
the CC BY label does not cover.

## Add test photos to the app (optional)

Once you have the datasets and have built `data/combined` (see "Train a model yourself" in the [README](README.md)),
this adds a "Test images" tab to the app, with about five test photos per disease:

```bash
pip install -r requirements-train.txt
python scripts/build_gallery.py --manifest data/combined/manifest.csv --out models/gallery
```

## Check new "field" datasets for copies

One tomato dataset described as real field photos turned out to be largely PlantDoc photos: 116 of its 195 septoria
photos were near-copies, 22 of them from our test set. We left it out. Before you add data, compare it with your test
photos.

## Please cite

- Hughes DP, Salathé M. An open access repository of images on plant health. 2015. arXiv:1511.08060.
- Mohanty SP, Hughes DP, Salathé M. Using deep learning for image-based plant disease detection. Front Plant Sci. 2016. doi:10.3389/fpls.2016.01419.
- Singh D, et al. PlantDoc: a dataset for visual plant disease detection. CoDS-COMAD 2020.
- Shingne S, Thakur P, Jangid A, Buchade P, Jain A, Agarwal M. Cotton Leaf Disease Dataset with Severity Levels, version 3. Mendeley Data; 2025. doi:10.17632/74jsdxtmx2.3.
- Paddy Doctor: doi:10.21227/hz4v-af08.
