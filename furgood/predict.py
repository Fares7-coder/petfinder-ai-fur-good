"""Inference helpers used by the Streamlit pages.

Models are loaded once with st.cache_resource only in the app layer;
these functions are plain Python so they also run in tests/CLI.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .features import (ADOPTION_FEATURES, ADOPTION_SPEED_LABELS,
                       ADOPTION_SPEED_MIDPOINT_DAYS, BOT_FEATURES, PHOTO_FLAGS,
                       PHOTO_FLAGS_NEGATIVE, build_adoption_features,
                       build_bot_features, build_pawpularity_features)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_models(models_dir: Path | None = None) -> dict:
    """Load all four joblib bundles. Trains synthetic fallback if missing."""
    d = Path(models_dir or MODELS_DIR)
    if not (d / "pawpularity_model.joblib").exists():
        from .train import train_all
        train_all(d, verbose=False)
    out = {}
    for name in ["pawpularity_model", "adoption_speed_model",
                 "fast_adoption_model", "bot_model"]:
        bundle = joblib.load(d / f"{name}.joblib")
        out[name] = bundle
    metrics_path = d / "metrics.json"
    out["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return out


def _predict(bundle: dict, frame: pd.DataFrame):
    return bundle["model"].predict(frame[bundle["features"]])


def predict_pawpularity(models: dict, flags: dict) -> float:
    feats = build_pawpularity_features(flags)
    frame = pd.DataFrame([feats])
    return float(max(0.0, min(100.0, _predict(models["pawpularity_model"], frame)[0])))


def predict_adoption(models: dict, profile: dict) -> dict:
    """Returns speed bucket (0-4), expected days, P(adopted <=30d)."""
    feats = build_adoption_features(profile)
    frame = pd.DataFrame([feats])[ADOPTION_FEATURES]
    speed_f = float(_predict(models["adoption_speed_model"], frame)[0])
    bucket = int(max(0, min(4, round(speed_f))))
    fast_p = float(models["fast_adoption_model"]["model"].predict_proba(frame)[:, 1][0])
    return {
        "speed": bucket,
        "speed_label": ADOPTION_SPEED_LABELS[bucket],
        "expected_days": ADOPTION_SPEED_MIDPOINT_DAYS[bucket],
        "prob_fast_30d": fast_p,
    }


def predict_bot_risk(models: dict, session: dict) -> float:
    feats = build_bot_features(session)
    frame = pd.DataFrame([feats])[BOT_FEATURES]
    return float(models["bot_model"]["model"].predict_proba(frame)[:, 1][0])


# --- Actionable tips: driven by the same flags/models, not hand-waving -----

_FLAG_TIPS = {
    "Subject Focus": "Make the pet the clear subject: fill more of the frame and remove background clutter.",
    "Eyes": "Get eye-level with the pet so both eyes are visible - eye contact stops scrollers.",
    "Face": "Show the whole face clearly; avoid side/back views as the cover photo.",
    "Near": "Move closer (or crop in) so the pet is large in the frame, not a dot in a yard.",
    "Action": "Try an action/play shot (fetching, playing) - movement reads as 'fun pet' in thumbnails.",
    "Accessory": "A collar/bandana/accessory can add personality; keep it simple and visible.",
    "Group": "A lively group/play shot is associated with slightly higher pawpularity in the real data - pets interacting stop thumbs.",
    "Collage": "Use one clean photo, not a collage - collage thumbnails are hard to read on mobile.",
    "Human": "Keep humans out of the cover shot where possible; the pet must be the story.",
    "Occlusion": "Remove fences, bars, hands or objects covering the pet.",
    "Info": "Remove text/poster overlays from the photo itself; put details in the description.",
    "Blur": "Retake sharper: tap to focus on the eyes, hold steady, good light. Blur is the clearest negative metadata flag in the real data (effects are modest - see notebook).",
}

_FLAG_FLIP_VALUE = {f: (0 if f in PHOTO_FLAGS_NEGATIVE else 1) for f in PHOTO_FLAGS}


def photo_tips(flags: dict) -> list[str]:
    tips = []
    for f in PHOTO_FLAGS:
        current = 1 if flags.get(f) else 0
        if current != _FLAG_FLIP_VALUE[f]:
            tips.append(_FLAG_TIPS[f])
    return tips


def profile_tips(profile: dict, feats: dict | None = None) -> list[str]:
    """Profile-field tips from the adoption feature builder."""
    f = feats or build_adoption_features(profile)
    tips = []
    if f["photo_amt"] < 4:
        tips.append(f"Add more photos: this profile has {int(f['photo_amt'])} - listings with 4+ photos adopt measurably faster in our model. Add clean shots of face, body and play.")
    if f["video_amt"] == 0:
        tips.append("Add a short video (10-20s of play/personality). Video is one of the strongest fast-adoption signals we found.")
    if f["desc_words_log"] < 4.6:  # ~100 words
        tips.append("Expand the description to ~100+ words: temperament, routines, what the pet loves, and any health notes. Longer, warmer descriptions correlate with faster adoption.")
    if f["desc_sentiment"] < 0.05:
        tips.append("Warm up the description tone (friendly, playful, gentle...). Our sentiment feature is a real adoption-speed predictor, not decoration.")
    if f["vaccinated_yes"] == 0:
        tips.append("Record vaccination status if done - 'vaccinated' is a top fast-adoption feature. If not yet done, say when it is booked.")
    if f["sterilized_yes"] == 0:
        tips.append("Record sterilization status if done; it is a strong trust signal for adopters.")
    if f["fee_missing"] == 0 and profile.get("Fee", 0) and float(profile.get("Fee", 0)) > 400:
        tips.append("The adoption fee is on the high side for this profile type and our model penalises it. Explain what the fee covers (vet checks, sterilization, food) to justify it.")
    if f["quantity"] > 1:
        tips.append("Multiple pets in one listing slow adoption. Split into one listing per pet, each with its own cover photo.")
    return tips


def what_if_photo(models: dict, flags: dict) -> list[dict]:
    """Rank single-flag fixes by predicted pawpularity gain (the Pro feature)."""
    base = predict_pawpularity(models, flags)
    rows = []
    for f in PHOTO_FLAGS:
        target = _FLAG_FLIP_VALUE[f]
        current = 1 if flags.get(f) else 0
        if current == target:
            continue
        trial = dict(flags); trial[f] = target
        gain = predict_pawpularity(models, trial) - base
        rows.append({"fix": f, "from": current, "to": target,
                     "predicted_gain": round(gain, 1), "tip": _FLAG_TIPS[f]})
    return sorted(rows, key=lambda r: -r["predicted_gain"])


def booster_score(pawpularity: float, prob_fast_30d: float) -> int:
    """0-100 composite shown to rescuers/donors.

    Weights 30/70 reflect validated signal strength on the real data:
    photo-metadata Pawpularity is weak alone (CV R-squared ~0, notebook
    section 4) while the adoption model carries real signal (AUC 0.68).
    Pawpularity is still displayed separately as a composition check.
    """
    return int(round(0.30 * pawpularity + 0.70 * prob_fast_30d * 100))
