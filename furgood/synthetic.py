"""Synthetic demo data shaped exactly like the two Kaggle starter datasets.

Purpose: let judges and the app run end-to-end before/independent of the
3.52 GB real download, and give the training script something to validate
against. The latent signal is documented per-generator so the notebook's
feature-importance story is honest: these files are NOT a substitute for
the real-data run described in the writeup limitations section.

Swap-in rule: if real files exist under data/real/, training uses them
and these generators are only used for the bot-filter logs (no real
clickstream exists in the starter data, so bot logs are always synthetic
and labelled as such).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import PHOTO_FLAGS, description_sentiment

_POS_WORDS = ["friendly", "playful", "gentle", "sweet", "happy", "healthy", "lovely", "calm"]
_NEUTRAL = ["rescued", "was", "found", "near", "the", "shelter", "and", "is", "looking", "for",
            "a", "home", "with", "food", "and"]
_RNG_SEED = 2026


def make_pawpularity(n: int = 5000, seed: int = _RNG_SEED) -> pd.DataFrame:
    """Mimics Pawpularity train.csv. Score = weighted flags + noise, 0-100."""
    rng = np.random.default_rng(seed)
    weights = {
        "Subject Focus": 16, "Eyes": 12, "Face": 14, "Near": 8, "Action": 5,
        "Accessory": 4, "Group": 3, "Collage": -6, "Human": -4,
        "Occlusion": -12, "Info": -5, "Blur": -15,
    }
    base_p = {"Subject Focus": .78, "Eyes": .72, "Face": .74, "Near": .68,
              "Action": .35, "Accessory": .28, "Group": .22, "Collage": .12,
              "Human": .18, "Occlusion": .15, "Info": .08, "Blur": .20}
    data = {f: (rng.random(n) < p).astype(int) for f, p in base_p.items()}
    score = np.full(n, 38.0)
    for f, w in weights.items():
        score += data[f] * w
    pawpularity = np.clip(score + rng.normal(0, 9, n), 0, 100)
    df = pd.DataFrame({"Id": np.arange(1, n + 1), **data, "Pawpularity": pawpularity.round(1)})
    return df


def _description(rng: np.random.Generator, adopted_fast: bool) -> str:
    n_pos = rng.integers(0, 5) if adopted_fast else rng.integers(0, 2)
    words = list(rng.choice(_NEUTRAL, size=rng.integers(8, 30)))
    words += list(rng.choice(_POS_WORDS, size=int(n_pos)))
    rng.shuffle(words)
    text = " ".join(words).capitalize() + "."
    if rng.random() < 0.25:
        text += " Please adopt!"
    return text


def make_adoption(n: int = 6000, seed: int = _RNG_SEED) -> pd.DataFrame:
    """Mimics Adoption Prediction train.csv (subset of columns we model)."""
    rng = np.random.default_rng(seed)
    is_dog = rng.random(n) < 0.55
    age = np.clip(rng.gamma(2.0, 18.0, n), 0, 240).astype(int)
    fee = np.where(rng.random(n) < 0.12, 0, rng.normal(180, 140, n)).clip(0, 900)
    vaccinated = rng.choice([1, 2, 3], n, p=[.62, .28, .10])
    dewormed = rng.choice([1, 2, 3], n, p=[.58, .32, .10])
    sterilized = rng.choice([1, 2, 3], n, p=[.45, .45, .10])
    health = rng.choice([1, 2, 3], n, p=[.68, .24, .08])  # 1 healthy .. 3 sick
    photo_amt = np.clip(rng.poisson(4, n), 0, 20)
    video_amt = (rng.random(n) < 0.18).astype(int) * rng.integers(1, 4, n)
    quantity = np.where(rng.random(n) < 0.82, 1, rng.integers(2, 5, n))

    # Latent appeal: drives observed adoption speed so models can learn it.
    appeal = (
        -0.55 * (fee / 300.0)
        + 0.65 * (vaccinated == 1) + 0.35 * (dewormed == 1) + 0.45 * (sterilized == 1)
        + 0.35 * (health == 1) - 0.55 * (health == 3)
        + 0.09 * photo_amt + 0.35 * (video_amt > 0)
        - 0.004 * age - 0.25 * (quantity > 1)
        + rng.normal(0, 0.55, n)
    )
    desc = [_description(rng, a > 0.6) for a in appeal]
    sentiment = np.array([description_sentiment(d) for d in desc])
    appeal += 2.0 * sentiment

    # Appeal -> AdoptionSpeed 0 (same day) .. 4 (>90 days).
    # Centred so the class mix is plausible (not almost all same-day).
    centred = appeal - 2.05
    speed = np.select(
        [centred > 1.4, centred > 0.8, centred > 0.1, centred > -0.7],
        [0, 1, 2, 3], default=4,
    ).astype(int)

    _names = ["Milo", "Bella", "Charlie", "Luna", "Max", "Mimi", "Rocky", "Coco", ""]
    _breed1 = rng.integers(1, 40, n)
    _mixed = rng.random(n) < 0.22
    _breed2 = np.where(_mixed, _breed1 + 100, 0)
    df = pd.DataFrame({
        "PetID": np.arange(100000, 100000 + n),
        # Official encoding (breed_labels.csv): Type 1 = dog, 2 = cat.
        "Type": np.where(is_dog, 1, 2),
        "Name": rng.choice(_names, n),
        "Breed1": _breed1, "Breed2": _breed2,
        "Age": age,
        "Gender": rng.choice([1, 2, 3], n, p=[.48, .48, .04]),
        "Fee": fee.round(2),
        "Vaccinated": vaccinated, "Dewormed": dewormed, "Sterilized": sterilized,
        "Health": health, "Quantity": quantity,
        "MaturitySize": rng.choice([1, 2, 3, 4], n, p=[.18, .42, .28, .12]),
        "FurLength": rng.choice([1, 2, 3], n, p=[.55, .30, .15]),
        "PhotoAmt": photo_amt, "VideoAmt": video_amt,
        "Description": desc,
        "AdoptionSpeed": speed,
    })
    return df


def make_bot_logs(n_human: int = 1600, n_bot: int = 400, seed: int = _RNG_SEED) -> pd.DataFrame:
    """Synthetic engagement-session logs for the abuse filter.

    No clickstream exists in the starter datasets, so this is documented
    synthetic data: humans act slowly/varied; bots burst, repeat, and
    visit many pets with brand-new thin profiles.
    """
    rng = np.random.default_rng(seed)

    def human(m):
        return pd.DataFrame({
            "actions_per_min": rng.uniform(0.3, 4.0, m),
            "unique_pets_per_min": rng.uniform(0.2, 2.5, m),
            "repeat_action_ratio": rng.uniform(0.0, 0.35, m),
            "account_age_days": rng.uniform(7, 1500, m),
            "profile_complete_ratio": rng.uniform(0.5, 1.0, m),
            "donation_zscore": rng.normal(0, 0.8, m),
            "is_bot": 0,
        })

    def bot(m):
        # 12% of bots mimic human pacing ("low-and-slow") so the filter
        # is good but not magically perfect - honest overlap.
        slow = rng.random(m) < 0.12
        apm = np.where(slow, rng.uniform(0.3, 4.0, m), rng.uniform(15, 90, m))
        upm = np.where(slow, rng.uniform(0.2, 2.5, m), rng.uniform(8, 45, m))
        rep = np.where(slow, rng.uniform(0.0, 0.35, m), rng.uniform(0.7, 1.0, m))
        age = np.where(slow, rng.uniform(30, 900, m), rng.uniform(0, 3, m))
        prof = np.where(slow, rng.uniform(0.5, 1.0, m), rng.uniform(0.0, 0.3, m))
        don = np.where(slow, rng.normal(0, 0.8, m), rng.uniform(2.0, 6.0, m))
        return pd.DataFrame({
            "actions_per_min": apm,
            "unique_pets_per_min": upm,
            "repeat_action_ratio": rep,
            "account_age_days": age,
            "profile_complete_ratio": prof,
            "donation_zscore": don,
            "is_bot": 1,
        })

    return pd.concat([human(n_human), bot(n_bot)], ignore_index=True).sample(
        frac=1.0, random_state=seed).reset_index(drop=True)


def example_pets() -> list[dict]:
    """Small hand-built demo profiles (original, synthetic) for the app."""
    base_desc = ("Friendly and playful rescue looking for a loving home. "
                 "Healthy, vaccinated and sterilized. Loves people!")
    return [
        {"name": "Mika", "type": "Cat", "Type": 2, "Name": "Mika", "Breed1": 307, "Breed2": 0,
         "Age": 8, "Gender": 2, "Fee": 120,
         "Vaccinated": 1, "Dewormed": 1, "Sterilized": 1, "Health": 1, "Quantity": 1,
         "MaturitySize": 1, "FurLength": 2, "PhotoAmt": 6, "VideoAmt": 1,
         "Description": base_desc, "goal_myr": 600, "raised_myr": 310,
         "flags": {"Subject Focus": 1, "Eyes": 1, "Face": 1, "Near": 1, "Blur": 0}},
        {"name": "Rocky", "type": "Dog", "Type": 1, "Name": "", "Breed1": 10, "Breed2": 0,
         "Age": 30, "Gender": 1, "Fee": 350,
         "Vaccinated": 2, "Dewormed": 2, "Sterilized": 3, "Health": 2, "Quantity": 1,
         "MaturitySize": 3, "FurLength": 1, "PhotoAmt": 2, "VideoAmt": 0,
         "Description": "Found near a market. Looking for a home.",
         "goal_myr": 1200, "raised_myr": 240,
         "flags": {"Subject Focus": 1, "Eyes": 0, "Face": 0, "Near": 0, "Blur": 1}},
        {"name": "Luna", "type": "Cat", "Type": 2, "Name": "Luna", "Breed1": 307, "Breed2": 315,
         "Age": 14, "Gender": 2, "Fee": 0,
         "Vaccinated": 1, "Dewormed": 1, "Sterilized": 0, "Health": 1, "Quantity": 3,
         "MaturitySize": 1, "FurLength": 3, "PhotoAmt": 4, "VideoAmt": 0,
         "Description": ("Sweet gentle calm mother cat with kittens. "
                         "Healthy and affectionate!"),
         "goal_myr": 450, "raised_myr": 405,
         "flags": {"Subject Focus": 1, "Eyes": 1, "Face": 1, "Near": 1, "Blur": 0}},
    ]
