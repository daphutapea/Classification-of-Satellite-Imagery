"""Streamlit web app - Satellite Land-Use Classifier (GC7, Daffa Hutapea).

Two pages:
  - Prediction: upload a satellite tile (or pick a bundled sample) -> predicted land-use class.
  - EDA: dataset overview and sample images.
Run locally with:  streamlit run src/streamlit_app.py
"""
import os
import streamlit as st
from PIL import Image

import prediction
import eda

st.set_page_config(page_title="Satellite Land-Use Classifier", page_icon="🛰️", layout="centered")

st.title("🛰️ Satellite Land-Use Classifier")
st.caption("EuroSAT | MobileNetV2 transfer learning | Graded Challenge 7 - Daffa Hutapea")

page = st.sidebar.radio("Navigation", ["Prediction", "EDA"])
_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["AnnualCrop", "Forest", "Highway", "Industrial", "River"]


def _sample_paths():
    """Collect a few bundled sample images for quick testing."""
    paths = {}
    for c in CLASSES:
        folder = os.path.join(_DIR, "sample_images", c)
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths[f"{c} - {f}"] = os.path.join(folder, f)
    return paths


if page == "EDA":
    eda.show_eda()
else:
    st.write(
        "Upload a satellite image tile, or pick one of the bundled samples, to classify its "
        "land-use type into one of: **AnnualCrop, Forest, Highway, Industrial, River**."
    )

    img = None
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    samples = _sample_paths()
    choice = st.selectbox("...or choose a sample image", ["(none)"] + list(samples.keys()))

    if uploaded is not None:
        img = Image.open(uploaded)
    elif choice != "(none)":
        img = Image.open(samples[choice])

    if img is not None:
        st.image(img.resize((200, 200)), caption="Input image")
        if st.button("Predict"):
            with st.spinner("Classifying..."):
                label, conf, probs = prediction.predict(img)
            st.success(f"Prediction: **{label}**  -  confidence **{conf * 100:.1f}%**")
            st.bar_chart(probs)
    else:
        st.info("Upload or select an image to enable prediction.")
