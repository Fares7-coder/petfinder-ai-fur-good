"""Streamlit-only helpers (kept out of the ML modules so tests stay light)."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from .predict import load_models

ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource(show_spinner="Loading FurGood models...")
def load_models_cached() -> dict:
    return load_models()


def photo_sharpness(uploaded) -> dict | None:
    """Estimate blur from an uploaded photo: variance of the gradient.

    Returns None if the file cannot be read as an image. Low sharpness
    suggests the 'Blur' pawpularity flag - the user confirms before it
    is used, so a soft artistic shot is never silently penalised.
    """
    try:
        img = Image.open(io.BytesIO(uploaded.getvalue())).convert("L")
    except Exception:
        return None
    arr = np.asarray(img, dtype=float)
    if arr.size < 100:
        return None
    grad = np.gradient(arr)
    sharpness = float(np.var(grad[0]) + np.var(grad[1]))
    return {"sharpness": sharpness, "looks_blurry": sharpness < 60.0, "width": img.width, "height": img.height}


def data_banner() -> None:
    """Tell judges plainly whether models were trained on real or synthetic data."""
    import json

    from .train import find_real_files
    found = find_real_files()
    # Deployed from the public repo, the raw CSVs are (correctly) not shipped;
    # the bundled models' metrics.json records their training provenance.
    metrics_path = ROOT / "models" / "metrics.json"
    sources = {}
    if metrics_path.exists():
        try:
            sources = json.loads(metrics_path.read_text(encoding="utf-8")).get("data_sources", {})
        except Exception:
            sources = {}
    both_real = all(str(sources.get(k, "")).startswith("real") for k in ("adoption", "pawpularity"))
    if both_real:
        st.success("Models trained on the real PetFinder.my starter datasets "
                   "(see models/metrics.json provenance; raw competition data is not redistributed in this repo).",
                   title="Real-data mode")
    elif found["adoption"] and found["pawpularity"]:
        st.success("Models trained on the real PetFinder.my starter datasets in data/real/.",
                   title="Real-data mode")
    elif found["adoption"] or found["pawpularity"]:
        st.warning("One real starter dataset found in data/real/; the other task uses synthetic demo data. "
                   "See docs/DATA_SETUP.md.", title="Partial real-data mode")
    else:
        st.info("Demo mode: models trained on synthetic data shaped like the real train.csv files, "
                "so every flow works end-to-end. Drop the real files into data/real/ and re-run "
                "scripts/train_models.py - no code changes needed. See docs/DATA_SETUP.md.",
                title="Synthetic-data demo mode")
