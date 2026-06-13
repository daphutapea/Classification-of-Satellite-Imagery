"""EDA page for the Streamlit app: dataset overview, class distribution, and sample tiles."""
import os
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["AnnualCrop", "Forest", "Highway", "Industrial", "River"]
# Number of images per class in the EuroSAT 5-class subset used for this project
COUNTS = {"AnnualCrop": 3000, "Forest": 3000, "Highway": 2500, "Industrial": 2500, "River": 2500}


def show_eda():
    st.header("Exploratory Data Analysis")
    st.markdown(
        "**Dataset:** EuroSAT (Sentinel-2 satellite imagery), a 5-class subset for "
        "land-use / land-cover classification."
    )

    st.subheader("Class distribution")
    df = pd.DataFrame({"class": list(COUNTS.keys()), "count": list(COUNTS.values())})
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(df["class"], df["count"], color="seagreen")
    ax.set_ylabel("Number of images")
    plt.xticks(rotation=15)
    for i, v in enumerate(df["count"]):
        ax.text(i, v + 30, str(v), ha="center", fontsize=8)
    st.pyplot(fig)
    st.caption("The subset is fairly balanced (ratio ~1.2:1), so accuracy is a representative metric.")

    st.subheader("Sample tiles per class")
    for c in CLASSES:
        folder = os.path.join(_DIR, "sample_images", c)
        if not os.path.isdir(folder):
            continue
        files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith((".jpg", ".jpeg", ".png"))][:3]
        cols = st.columns(len(files) + 1)
        cols[0].markdown(f"**{c}**")
        for col, f in zip(cols[1:], files):
            col.image(Image.open(os.path.join(folder, f)).resize((96, 96)))
