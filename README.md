# Tomato leaf checker

Upload a photo of one tomato leaf and see the 3 most likely results out of 9 problems and healthy.
If the picture does not look like a tomato leaf, the app says so instead of naming a disease.
MobileNetV3 Small (PyTorch), Streamlit interface.

## Run it
    pip install -r requirements.txt
    streamlit run app.py

## How well it does
| Test pictures | Result |
|---|---|
| 3,617 tomato leaves | 97.6% right, 5 wrongly refused |
| 500 strawberry and squash leaves (plants never used in training) | 85.8% refused |
| 500 everyday objects | 100% refused |
| 1,880 patterns and textures | 99.9% refused |

Read these numbers with care:
- Tomato photos are split 80/20 by leaf where the dataset says which leaf. It does so for only 11,411 of 18,160 photos, so the tomato score may be too high.
- The objects and textures come from the same collections as the training pictures, so your own photos may do worse.
- About 1 in 7 strawberry and squash leaves still got a tomato result.
- The leaf photos are close-ups on plain backgrounds. Photos taken in a field are likely to do worse; this has not been tested.

This is a guess, not a diagnosis. Ask a plant expert before treating a crop.

## Data
- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset). Mohanty, Hughes and Salathé,
  *Using deep learning for image-based plant disease detection*, Frontiers in Plant Science, 2016.
- [Imagenette](https://github.com/fastai/imagenette), a subset of ImageNet, for everyday objects.
- [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/). Cimpoi et al.,
  *Describing textures in the wild*, CVPR 2014. Provided for research purposes.
