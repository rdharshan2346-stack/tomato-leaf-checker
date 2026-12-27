# Tomato leaf checker

Upload a photo of one tomato leaf and see the 3 most likely results out of 10 classes
(9 problems and healthy). MobileNetV3 Small (PyTorch), Streamlit interface.

## Run it
    pip install -r requirements.txt
    streamlit run app.py

## How well it does
97.2% on 3,617 PlantVillage test photos, split 80/20 by leaf where the dataset says which leaf.

Read that number with care:
- The dataset gives leaf information for only 11,411 of 18,160 photos, so the score may be too high.
- The photos are close-ups on plain backgrounds. Field photos are likely to do worse; this has not been tested.
- It knows tomato leaves only, and will still guess for any other picture.

This is a guess, not a diagnosis. Ask a plant expert before treating a crop.

## Data
[PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset). Mohanty, Hughes and Salathé,
*Using deep learning for image-based plant disease detection*, Frontiers in Plant Science, 2016.
