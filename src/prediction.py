"""Model loading + inference utilities for the Streamlit app.

The saved model (`best_model.h5`) is a MobileNetV2 transfer-learning model that already
contains its own preprocessing (Rescaling to [-1, 1]) and augmentation layers (inactive at
inference). So we only need to resize an input image to 128x128 and feed raw [0, 255] pixels.
"""
import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image

_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 128

_model = None
_labels = None


def load_artifacts():
    """Lazy-load the trained model and label map (cached after first call)."""
    global _model, _labels
    if _model is None:
        _model = tf.keras.models.load_model(os.path.join(_DIR, "best_model.h5"))
        with open(os.path.join(_DIR, "labels.json")) as f:
            _labels = json.load(f)
    return _model, _labels


def preprocess(img):
    """PIL image -> (1, 128, 128, 3) float32 array in [0, 255]."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype="float32")
    return np.expand_dims(arr, axis=0)


def predict(img):
    """Return (label, confidence, {class: probability}) for a PIL image."""
    model, labels = load_artifacts()
    probs = model.predict(preprocess(img), verbose=0)[0]
    idx = int(np.argmax(probs))
    prob_map = {labels[str(i)]: float(p) for i, p in enumerate(probs)}
    return labels[str(idx)], float(probs[idx]), prob_map
