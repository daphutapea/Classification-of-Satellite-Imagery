---
title: Classification Of Satellite Imagery
emoji: 🚀
colorFrom: red
colorTo: red
sdk: docker
app_port: 8501
tags:
- streamlit
pinned: false
short_description: Land-Use Classification of Satellite Imagery (Comp. Vision)
---

# Satellite Land-Use Classifier

A Streamlit web app that classifies a satellite image tile into one of five EuroSAT land-use
classes: **AnnualCrop, Forest, Highway, Industrial, River**.

The model is a **MobileNetV2** transfer-learning network (ImageNet backbone, fine-tuned on a
5-class EuroSAT subset), reaching ~97% test accuracy. It is the deliverable of Graded Challenge 7
(Computer Vision) by Daffa Hutapea.

## Pages
- **Prediction** - upload a tile (or pick a bundled sample) and get the predicted class plus a
  per-class probability chart.
- **EDA** - dataset overview, class distribution, and sample tiles per class.

## Run locally
    pip install -r requirements.txt
    streamlit run src/streamlit_app.py

## Deployment
This Space runs as a Docker container (see `Dockerfile`). The trained model lives at
`src/best_model.h5` with its label map at `src/labels.json`.
