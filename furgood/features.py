"""Feature engineering shared by the notebook, training script and app.

One implementation used everywhere, so what judges validate in the notebook
is exactly what runs in the live demo. Works for both the real Kaggle
starter files and the synthetic demo files (same column names).
"""
from __future__ import annotations

import math
import re

# --- Pawpularity: the 12 binary photo-composition flags (real column names) ---
PHOTO_FLAGS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]

# Flags whose "good" state is 0 (undesirable photo attributes per the
# competition metadata definitions). On the real data the metadata effects
# are small (notebook §4) - directions follow the definitions + model sign.
PHOTO_FLAGS_NEGATIVE = {"Collage", "Human", "Occlusion", "Info", "Blur"}

# --- Adoption: numeric feature set built from the real train.csv columns ---
ADOPTION_FEATURES = [
    "is_dog", "age_months_log", "gender_male", "fee_log", "fee_missing",
    "vaccinated_yes", "dewormed_yes", "sterilized_yes", "health",
    "quantity", "photo_amt", "video_amt", "maturity_size", "fur_length",
    "desc_words_log", "desc_sentiment", "desc_has_exclaim",
    "name_present", "mixed_breed",
]

ADOPTION_SPEED_LABELS = {
    0: "Same day",
    1: "1-7 days",
    2: "8-30 days",
    3: "31-90 days",
    4: "Over 90 days",
}
ADOPTION_SPEED_MIDPOINT_DAYS = {0: 0, 1: 4, 2: 19, 3: 60, 4: 120}

# Lightweight lexicon sentiment for pet descriptions. Deliberately dependency
# free (no TextBlob/NLTK download) so the deployed app stays near-zero cost.
_POSITIVE = {
    "friendly", "playful", "gentle", "happy", "sweet", "cute", "lovely",
    "adorable", "loving", "cheerful", "calm", "smart", "healthy", "strong",
    "energetic", "affectionate", "loyal", "obedient", "trained", "rescued",
    "adopted", "vaccinated", "sterilized", "neutered", "spayed", "good",
    "great", "beautiful", "charming", "funny", "active", "young", "small",
}
_NEGATIVE = {
    "sick", "aggressive", "biting", "scared", "injured", "missing", "lost",
    "abandoned", "neglected", "skinny", "dirty", "flea", "mange", "dying",
    "urgent", "desperate", "pain", "suffering", "abuse", "cruel",
}
_TOKEN_RE = re.compile(r"[a-z']+")


def description_sentiment(text: str | None) -> float:
    """Lexicon sentiment in roughly [-1, 1]: (pos - neg) / sqrt(word count)."""
    if not text:
        return 0.0
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0
    pos = sum(t in _POSITIVE for t in tokens)
    neg = sum(t in _NEGATIVE for t in tokens)
    return max(-1.0, min(1.0, (pos - neg) / math.sqrt(len(tokens)) * 2.0))


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        f = float(value)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def build_adoption_features(row: dict) -> dict:
    """Map one raw profile (real or synthetic column names) to model features."""
    raw_desc = row.get("Description")
    desc = raw_desc if isinstance(raw_desc, str) else ""
    words = len(_TOKEN_RE.findall(desc.lower()))
    fee = _safe_float(row.get("Fee"), default=float("nan"))
    fee_missing = 1.0 if (math.isnan(fee) or fee <= 0) else 0.0
    raw_name = row.get("Name")
    breed1 = _safe_float(row.get("Breed1"))
    breed2 = _safe_float(row.get("Breed2"))
    return {
        # Verified against the official breed_labels.csv: Type 1 = dog breeds,
        # Type 2 = cat breeds (an early draft had this backwards).
        "is_dog": 1.0 if _safe_float(row.get("Type")) == 1 else 0.0,
        "age_months_log": math.log1p(max(0.0, _safe_float(row.get("Age")))),
        "gender_male": 1.0 if _safe_float(row.get("Gender")) == 1 else 0.0,
        "fee_log": math.log1p(max(0.0, 0.0 if math.isnan(fee) else fee)),
        "fee_missing": fee_missing,
        "vaccinated_yes": 1.0 if _safe_float(row.get("Vaccinated")) == 1 else 0.0,
        "dewormed_yes": 1.0 if _safe_float(row.get("Dewormed")) == 1 else 0.0,
        "sterilized_yes": 1.0 if _safe_float(row.get("Sterilized")) == 1 else 0.0,
        "health": _safe_float(row.get("Health"), 2.0),
        "quantity": _safe_float(row.get("Quantity"), 1.0),
        "photo_amt": _safe_float(row.get("PhotoAmt")),
        "video_amt": _safe_float(row.get("VideoAmt")),
        "maturity_size": _safe_float(row.get("MaturitySize"), 2.0),
        "fur_length": _safe_float(row.get("FurLength"), 2.0),
        "desc_words_log": math.log1p(words),
        "desc_sentiment": description_sentiment(desc),
        "desc_has_exclaim": 1.0 if "!" in desc else 0.0,
        "name_present": 1.0 if (isinstance(raw_name, str) and raw_name.strip()) else 0.0,
        "mixed_breed": 1.0 if (breed2 != 0 and breed1 != breed2) else 0.0,
    }


def build_pawpularity_features(flags: dict) -> dict:
    """12 binary flags -> float dict (missing flags default to 0)."""
    return {f: (1.0 if flags.get(f) else 0.0) for f in PHOTO_FLAGS}


BOT_FEATURES = [
    "actions_per_min", "unique_pets_per_min", "repeat_action_ratio",
    "account_age_days_log", "profile_complete_ratio", "donation_zscore",
]


def build_bot_features(row: dict) -> dict:
    return {
        "actions_per_min": _safe_float(row.get("actions_per_min")),
        "unique_pets_per_min": _safe_float(row.get("unique_pets_per_min")),
        "repeat_action_ratio": _safe_float(row.get("repeat_action_ratio")),
        "account_age_days_log": math.log1p(max(0.0, _safe_float(row.get("account_age_days")))),
        "profile_complete_ratio": _safe_float(row.get("profile_complete_ratio")),
        "donation_zscore": _safe_float(row.get("donation_zscore")),
    }
