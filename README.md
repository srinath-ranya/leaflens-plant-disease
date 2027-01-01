<img src="figures/caterpillar.svg" alt="A caterpillar eating a leaf" width="200">

# LeafLens: plant disease diagnosis from leaf photos

[![Trained models: release v1.0](https://img.shields.io/badge/trained%20models-release%20v1.0-1F4D3A)](https://github.com/srinath-ranya/leaflens-plant-disease/releases/tag/v1.0)

**A model that is 99.5% right on lab photos of leaves is right 76% of the time on real-world ones.** LeafLens is an app
that runs on your own computer, names the likely disease on a leaf and tells you how far to trust the answer. This
repository has the app, the code behind it and the tests that show where it fails.

> **Research only, not farming advice.** Check with a local expert before you treat a crop. Rice answers are not reliable.

![LeafLens start page: upload a leaf photo, choose a model and crop](figures/app.png)

## Try it

You need **Python 3.10 or newer** and about 1 GB of free disk space. No graphics card, account or internet connection is needed once it is
installed, and your photos stay on your computer.

1. **Get the code.** Press **Code > Download ZIP** on this page and unzip it, or:

   ```bash
   git clone https://github.com/srinath-ranya/leaflens-plant-disease.git
   ```

2. **Get the models.** Download
   [leaflens-app-v1.0.zip](https://github.com/srinath-ranya/leaflens-plant-disease/releases/download/v1.0/leaflens-app-v1.0.zip)
   (307 MB) and unzip it **into the folder from step 1**, so that `models` and `site` sit next to `run_app.py`.

3. **Install and start.** In that folder:

   ```bash
   pip install -r backend/requirements.txt
   python run_app.py
   ```

Your browser opens http://127.0.0.1:8000. Upload a leaf photo to check it. Press Ctrl+C in the
terminal to stop.

| If you see | Do this |
| --- | --- |
| `Missing folder(s): models, site` | Unzip the download from step 2 next to `run_app.py`, not into a folder of its own |
| `Missing Python package` | Run the `pip install` line again with the same Python |
| The port is already in use | `python run_app.py --port 9000` |

## What the app does

- **Names the disease** and shows the other likely answers, with a confidence that was checked against real results.
- **Lets you name the crop**, which raises accuracy on PlantDoc and cotton photos from 80% to 84%.
- **Says when it doesn't know**: a photo unlike its training photos gets "Not a leaf we studied".
- **Warns about look-alike diseases** and says what to look for to tell them apart.
- **Checks each leaf** in a photo with several leaves.
- **Compares six models** on the same photo.

It covers 14 crops from PlantVillage (including tomato, potato, maize, apple and grape), plus rice and cotton: 52 crop
and disease classes.

## How well it works

Default model (ConvNeXt-Tiny), on test photos:

| Test photos | Right | Keep in mind |
| --- | --- | --- |
| PlantVillage: lab, plain background | 99.5% | Much easier than real photos |
| PlantDoc: real-world, mixed crops | 75.9% | 27 of the 514 turned out to be copies of training photos, which adds about half a point or less |
| Cotton, field | 91.8% | Mostly healthy leaves; 26 of the 38 diseased ones are right |
| Rice, field, unseen photo sessions | 45.1% | Not reliable |

![Accuracy on lab photos and on field photos for nine models](web/public/under-the-hood/lab-vs-field.png)

*Every model is near perfect on lab photos and much weaker on field photos. Three of the nine are not in the app.*

## What we found

| Question | Answer | More |
| --- | --- | --- |
| Do duplicate photos explain the famous 99% on PlantVillage? | No. 21% of test leaves also appear in training, yet removing them barely changes the score | [note 01](notes/01-duplicate-photos.md) |
| Do lab-trained models work on real photos? | No: 12-30%. Adding 1,801 real photos gives 58-74% | [note 02](notes/02-lab-to-field.md) |
| Can published rice scores be trusted? | Not for a new field: 93-98% becomes 38-52% when whole photo sessions are held out | [note 03](notes/03-rice.md) |
| Why does it stop at 80%? | Wrong photos have no similar training photo of the true disease | [note 04](notes/04-why-80-percent.md) |
| What didn't help? | Lesion crops, higher resolution, ensembles, wavelets | [note 05](notes/05-what-didnt-work.md) |

All tables: [RESULTS.md](RESULTS.md).

## Datasets

No dataset photos are included. Download them from their sources; licences and citations are in [DATA.md](DATA.md).

| Dataset | Used for |
| --- | --- |
| [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) | Lab photos, 14 crops |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) and its [leaf boxes](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) | Real-world photos |
| [Paddy Doctor](https://doi.org/10.21227/hz4v-af08) | Rice field photos |
| [Cotton leaf disease](https://doi.org/10.17632/74jsdxtmx2.3) | Cotton field photos |

## What is here

| Folder | Contents |
| --- | --- |
| `run_app.py` | Starts the app |
| `backend/` | The app's server (FastAPI) and its tests. API guide: http://127.0.0.1:8000/docs while the app runs |
| `web/` | The app's web pages (Next.js) |
| `scripts/`, `configs/` | Dataset checks, training, evaluation and export |
| `splits/` | Which photo is in training, validation or test |
| `notes/` | One short note per study |

<details>
<summary><b>Change the app</b></summary>

You need [Node.js](https://nodejs.org) 20 or newer to change the web pages. Start the backend, then the pages in a second terminal:

```bash
cd backend
uvicorn main:app --port 8082
```

```bash
cd web
npm install
npm run dev          # http://localhost:3000, updates as you edit
npm run build        # writes the finished pages to ../site
```

Run the backend tests with the models in place:

```bash
pip install -r backend/requirements-dev.txt
cd backend
pytest tests
```

</details>

<details>
<summary><b>Train a model yourself</b></summary>

You need an NVIDIA graphics card. We used Python 3.12 and a laptop RTX 4060 with 8 GB; one model took 28-96 minutes. Install
[PyTorch](https://pytorch.org) for your system first, then:

```bash
pip install -r requirements-train.txt
```

Download the datasets from [DATA.md](DATA.md) and set their folders in `configs/datasets.yaml`. Then, in bash:

```bash
# 1. one dataset from the four sources, with our splits
python scripts/build_dataset.py --sources configs/datasets.yaml --only pv38 plantdoc paddy_doctor cotton \
    --crops apple bell_pepper blueberry cherry maize grape orange peach potato raspberry soybean squash strawberry tomato rice cotton \
    --dedupe group --max-dist 2 --split-file splits/pv38lg_pd_paddy_cotton.csv --resize 256 --out data/combined

# 2. train (EfficientNet-B0; for ConvNeXt use --arch convnext_tiny --lr 1e-4)
python scripts/train.py --manifest data/combined/manifest.csv --arch efficientnet_b0 --lr 1e-3 --epochs 15 --patience 5 \
    --seed 0 --aug strong --balanced --field-weight 2 --select field --name my_model

# 3. add it to the app
python scripts/export_registry.py --run runs/<run folder> --manifest data/combined/manifest.csv \
    --registry models --model-id my-model --name "My model"
```

The split files expect the file names of the datasets as we downloaded them. The default model was also trained on single
leaves cut out with `scripts/build_leaf_detection.py` and `scripts/add_leaf_crops.py`. Each script explains its options
at the top.

</details>

## Licences

- **Code:** MIT ([LICENSE](LICENSE)).
- **Text and charts:** CC BY 4.0 ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)).
- **Trained models: non-commercial use only**, CC BY-NC-SA 4.0, because of the photos they learned from ([WEIGHTS.md](WEIGHTS.md)).
- **Datasets:** no photos are included; links and terms are in [DATA.md](DATA.md).

## Authors and citation

Dr. Srinath Ranya and Ayush Kabra. Capstone project, AI Masterclass Cohort 6, December 2026.

Ranya S, Kabra A. *LeafLens: plant disease diagnosis from leaf photos, tested on real field photos.* Version 1.0; 2026.
Machine-readable: [CITATION.cff](CITATION.cff).
