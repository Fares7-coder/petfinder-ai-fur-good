# FurGood Booster — PetFinder.my "AI Fur Good" hackathon entry

A working digital fundraising system: classical ML scores a pet listing's photo
(Pawpularity) and expected adoption speed, ranks concrete fixes, and a transparent
booster score is shown to donors/sponsors funding that pet's care. Verified community
actions earn points that unlock a sponsor pool, protected by a bot filter. Rescuers can
buy a Pro ranking (RM12 simulated; free for shelters). **All payments are simulated
sandbox checkout. No PetFinder.my data is scraped.**

## Run it

```bash
pip install -r requirements.txt
python scripts/train_models.py     # trains on real data if present, else synthetic demo data
streamlit run streamlit_app.py
```

Pages: **Home** (how it works + live scores) · **Boost my pet** (score a fresh
photo/profile, top fixes free, Pro ranks all fixes) · **Sponsor a pet** (sandbox
checkout) · **Community actions** (points + live bot-risk sliders) ·
**Dashboard and costs** (session totals + per-1,000-user unit economics).

Demo shelter code for Pro: `SHELTER2027` (hinted in the UI for judges).

## Data — swap in the real starter files (2 minutes)

Only the two `train.csv` files are needed (photos not needed — our models use the
12 photo flags and tabular/text profile fields). Verified copies are already in
`data/real/` (see provenance + SHA-256 in [docs/DATA_SETUP.md](docs/DATA_SETUP.md));
the app banner confirms "real" mode. If the files are absent, the app falls back to
documented synthetic demo data shaped exactly like the real columns
(`furgood/synthetic.py`) and labels itself accordingly. Real-data CV headlines:
adoption-speed R² 0.13, fast-adoption AUC 0.68, metadata-only Pawpularity R² ≈ 0
(an honest finding — see notebook §4).

## Repo map

| Path | What |
|---|---|
| `streamlit_app.py`, `app_pages/` | Live demo (Streamlit, top-nav multipage) |
| `furgood/features.py` | Feature engineering shared by notebook + app |
| `furgood/train.py`, `scripts/train_models.py` | CV model selection + training; writes `models/` |
| `notebooks/furgood_booster_notebook.ipynb` | Self-contained Kaggle notebook (EDA → CV → error analysis) |
| `docs/WRITEUP.md` | Kaggle Writeup draft (≤1,500 words) |
| `docs/COST_MODEL.md` | Per-1,000-user cost vs funds-raised workings |
| `docs/VIDEO_SCRIPT.md` | 3-minute demo video storyboard |
| `docs/SUBMISSION_CHECKLIST.md` | Step-by-step Kaggle submission checklist |
| `docs/PLAN.md` | Solo ~2 hrs/week plan to 28 Feb 2027 |
| `tests/test_furgood.py` | Feature/model tests + headless AppTest for every page |

## Why it targets the rubric

- **Data science (30%)**: real targets (Pawpularity, AdoptionSpeed) with mean/linear
  baselines, 5-fold CV model selection, permutation importance, per-class error analysis.
- **Impact & viability (30%)**: three paying paths (donations, sponsor pool, Pro) +
  bot/abuse filtering with a live risk demo.
- **Functionality (20%)**: works on judge-typed fresh inputs and photo uploads;
  graceful empty/error states; headless-tested pages.
- **Cost (10%)**: four small CPU models cached in memory, zero paid APIs;
  Dashboard computes cost vs funds per 1,000 users live.
- **Writeup/video (10%)**: `docs/WRITEUP.md` + `docs/VIDEO_SCRIPT.md`.

Licence note: if selected as a winner we will release code under MIT/Apache-2.0
(per competition rules). Competition data itself is never redistributed (gitignored).
