# Trained models: what is in the download and what you may do with it

The models are attached to the GitHub release as `leaflens-app-v1.0.zip`. They are not in the git files.

**Licence: non-commercial use only, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).** You may use,
share and adapt the models for non-commercial purposes if you credit this work and the datasets in [DATA.md](DATA.md)
and share changes under the same licence. The reason is that every classifier learned from a PlantVillage copy with that
licence. The classifiers also learned from a Kaggle copy of Paddy Doctor whose terms we could not confirm.

| Folder in `models/` | Model | Size | PlantDoc | Cotton | Rice |
| --- | --- | --- | --- | --- | --- |
| `convnext-combined` | ConvNeXt-Tiny, **the default** | 112 MB | 75.9% | 91.8% | 45.1% |
| `effb0-combined` | EfficientNet-B0, small and fast | 16 MB | 68.5% | 90.8% | 46.1% |
| `a12-combined` | EfficientNet-B0 with a crop and symptom head | 17 MB | 66.5% | 92.9% | 45.2% |
| `wavkan-effb0-combined` | EfficientNet-B0 with a wavelet (Wav-KAN) head | 17 MB | 65.6% | 91.3% | 42.7% |
| `mobilenetv3-combined` | MobileNetV3-Large | 17 MB | 62.8% | 91.3% | 43.8% |
| `mobilenetv4-combined` | MobileNetV4-Small, the smallest | 10 MB | 60.3% | 92.9% | 43.4% |
| `leaf-detector` | SSDLite, finds the leaves in a photo | 14 MB | | | |

Each classifier folder has the network (`model.onnx`), its class names, its confidence calibration and test results
(`meta.json`, `report.json`), and features of training photos (`bank.npy`) used to spot photos unlike anything it saw.
No training photos are included.

The networks started from ImageNet weights (timm, torchvision).

> Research only. Do not rely on these models to decide how to treat a crop.
