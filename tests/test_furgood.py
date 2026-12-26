"""Lightweight tests: feature logic, tips, and a headless app smoke test."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from furgood.features import build_adoption_features, description_sentiment
from furgood.predict import load_models, photo_tips, predict_adoption, predict_pawpularity, what_if_photo
from furgood.synthetic import example_pets


def test_sentiment_direction():
    assert description_sentiment("friendly playful happy lovely cat") > 0.2
    assert description_sentiment("sick injured abandoned neglected dog") < -0.2
    assert description_sentiment("") == 0.0


def test_adoption_features_from_raw_row():
    # Official encoding (breed_labels.csv): Type 1 = dog, 2 = cat.
    row = {"Type": 2, "Name": "Mika", "Breed1": 307, "Breed2": 0, "Age": 8, "Gender": 2,
           "Fee": 120, "Vaccinated": 1, "Dewormed": 1,
           "Sterilized": 1, "Health": 1, "Quantity": 1, "PhotoAmt": 6, "VideoAmt": 1,
           "MaturitySize": 1, "FurLength": 2, "Description": "Friendly playful cat!"}
    feats = build_adoption_features(row)
    assert feats["is_dog"] == 0.0 and feats["vaccinated_yes"] == 1.0
    assert feats["name_present"] == 1.0 and feats["mixed_breed"] == 0.0
    assert feats["desc_has_exclaim"] == 1.0 and feats["fee_missing"] == 0.0
    assert build_adoption_features({**row, "Fee": 0})["fee_missing"] == 1.0
    assert build_adoption_features({**row, "Type": 1})["is_dog"] == 1.0
    assert build_adoption_features({**row, "Breed2": 315})["mixed_breed"] == 1.0
    assert build_adoption_features({**row, "Description": None})["desc_words_log"] == 0.0


def test_models_score_and_tips():
    models = load_models()
    good = example_pets()[0]
    bad = example_pets()[1]
    assert predict_pawpularity(models, good["flags"]) > predict_pawpularity(models, bad["flags"])
    assert predict_adoption(models, good)["prob_fast_30d"] > predict_adoption(models, bad)["prob_fast_30d"]
    tips = photo_tips(bad["flags"])
    assert any("Blur" in t or "sharper" in t for t in tips)
    ranked = what_if_photo(models, bad["flags"])
    assert ranked and ranked[0]["predicted_gain"] >= 0  # best fix should not hurt


def test_app_smoke_all_pages():
    from streamlit.testing.v1 import AppTest
    for page in ["app_pages/home.py", "app_pages/booster.py", "app_pages/sponsor.py",
                 "app_pages/community.py", "app_pages/dashboard.py"]:
        at = AppTest.from_file(str(ROOT / "streamlit_app.py"))
        at.switch_page(page)
        at.run(timeout=60)
        assert not at.exception, f"{page}: {list(at.exception)}"
