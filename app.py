import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from src.model import build_model
from src.dataset import get_transforms
MODEL_PATH = Path("models/leaf_model.pth")
CLASSES_PATH = Path("models/class_names.json")


@st.cache_resource
def load_model_and_classes() -> tuple[torch.nn.Module, list[str]]:
    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    model = build_model(num_classes=len(class_names))
    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, class_names

def format_label(raw_name: str) -> str:
    return raw_name.replace("Potato___", "").replace("_", " ").title()

st.title("Potato Leaf Disease Classifier")
st.write("Upload a potato leaf photo to check for early blight, late blight, or healthy foliage.")

model, class_names = load_model_and_classes()
_, val_transform = get_transforms()

uploaded_file = st.file_uploader(
    "Choose a leaf image (JPG or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Photo", width=350)

    input_tensor = val_transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(probs.argmax().item())
    pred_raw = class_names[pred_idx]
    pred_label = format_label(pred_raw)
    confidence = float(probs[pred_idx].item())

    st.subheader(f"Prediction: {pred_label}")
    if "healthy" in pred_raw.lower():
        st.success(f"Confidence: {confidence:.1%}")
    else:
        st.warning(f"Confidence: {confidence:.1%}")

    
    if confidence < 0.70:
        st.info(
        "Borderline confidence — consider checking another angle, a clearer close-up, "
        "or verifying with an agronomist."
    )   
    st.write("Class probabilities:")
    for raw_name, prob in zip(class_names, probs.tolist()):
        st.write(f"**{format_label(raw_name)}** — {prob:.1%}")
        st.progress(prob)

    st.caption(
        "Note: Trained on PlantVillage images (single leaves on plain backgrounds), "
        "so outdoor field photos with complex backgrounds can produce lower accuracy."
    )