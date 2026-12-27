# Tomato leaf checker: upload a photo, see the 3 most likely results
import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms as T
from pathlib import Path

MODEL_FILE = Path(__file__).with_name("tomato_model.pt")
SURE_ENOUGH = 0.70   # below this we warn. A starting guess, not a measured value


@st.cache_resource       # load the model once, not on every click
def load_model(version):      # a new model file means a new version, so the old copy is not reused
    saved = torch.load(MODEL_FILE, map_location="cpu")
    model = models.mobilenet_v3_small()
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()         # switch off training behaviour
    return model, [c.replace("Tomato___", "").replace("_", " ") for c in saved["classes"]]


# must match the test-time preparation used in training
prepare = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title("Tomato leaf checker")
st.caption("Made for tomato leaves only. Trained on close-up photos with plain backgrounds, "
           "so field photos will be less reliable.")

if not MODEL_FILE.exists():
    st.error("Put tomato_model.pt in the same folder as app.py, then reload.")
    st.stop()

photo = st.file_uploader("Photo of one tomato leaf", type=["jpg", "jpeg", "png"])
if photo:
    image = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")  # keep phone photos upright
    st.image(image, width=300)
    model, names = load_model(MODEL_FILE.stat().st_mtime)
    with torch.no_grad():
        chances = model(prepare(image).unsqueeze(0)).softmax(1)[0]
    best, index = chances.topk(3)
    if names[index[0]] == "Not a tomato leaf":   # the 11th answer: refuse to name a disease
        st.warning("This doesn't look like a tomato leaf. Upload a clear photo of one tomato leaf.")
        st.stop()
    if best[0] < SURE_ENOUGH:
        st.warning("Not sure about this one. Try a closer, well-lit photo of one leaf.")
    for p, i in zip(best.tolist(), index.tolist()):
        st.progress(p, text=f"{names[i]}: {p:.0%}")
    st.info("This is a guess, not a diagnosis. Ask a plant expert before treating a crop.")
