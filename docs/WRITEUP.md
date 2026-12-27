# FurGood Booster — better listings, funded pets, faster adoptions

**One-liner:** ML scores a pet listing's cover photo and profile, tells the rescuer
exactly what to fix, and shows that score to donors funding the pet's care — Premium
(Pro), Impact (donations) and Community (sponsor pool) in one system.

## The problem

PetFinder.my lists 230,000+ animals with 89,000 adoptions. Two leaks lose money and
homes. First, **weak listings**: a blurry, far-away, human-holding-the-pet cover photo
or a two-line description gets scrolled past — the pet waits, and food/vet costs mount.
Second, **generic fundraising**: a lonely "Donate Now" button rarely converts a
pet-lover's impulse into funding for a specific animal. Rescuers have no time and no
budget for expensive AI tools. We built the add-on that fixes both leaks with models
that cost almost nothing to run. (We never scrape PetFinder.my; the demo uses the
starter datasets and clearly-labelled synthetic example pets.)

## The system (live demo: https://furgood-booster.streamlit.app/)

**1. Boost my pet (Premium feature).** A rescuer pastes any profile and ticks its cover
photo's 12 composition flags (optional photo upload adds a sharpness check for Blur).
In milliseconds they get a Pawpularity score (0–100), P(adopted within 30 days), an
expected adoption window and a 0–100 Booster score (30% pawpularity + 70% fast-adoption
probability; weights reflect validated signal strength — see below), then the top fixes
free. **Pro (simulated RM12 ≈ US$2.99/listing; free for registered shelters/rescuers)**
ranks *every* single-flag fix by predicted gain — honestly small on the real metadata
model (unblurring our weakest example ≈ +4 points; notebook §4 explains why). Willingness
to pay is anchored on one avoided week of boarding/feed vs RM12.

**2. Sponsor a pet (Impact).** Donors fund a *named* pet's food/vet goal through
simulated sandbox checkout (no real charges in the demo; production path: a licensed
Malaysian gateway such as Stripe/FPX with verified shelter payouts). The pet's Booster
score and expected window are shown *before* donating. Receipts state the illustrative
split: 92% to that pet's care, 5% platform operations, 3% payment costs.

**3. Community actions (Community Engagement).** Viewing profiles, scoring a pet,
sharing (simulated), a pet-care quiz and donating earn Fur Points. Verified points
unlock a sponsor pool at RM0.05/point (RM500/day cap, simulated). Every claim passes a
bot classifier (below); burst-farmed points earn nothing.

## Data science (public Kaggle notebook attached in Project Files)

Models use the two starter datasets — Adoption Prediction (14,993 profiles) and
Pawpularity (9,912 photos) — via the exact feature code deployed in the app
(`furgood/features.py`), so notebook validation *is* app behaviour.

- **Pawpularity regressor:** 12 binary photo flags → 0–100 score.
- **Adoption-speed regressor:** profile fields (type, age, fee, vaccination/deworming/
  sterilization, health, photo/video counts) + description features (length, lexicon
  sentiment, exclamation) → AdoptionSpeed 0–4, shown as an expected window.
- **Fast-adoption classifier:** same features → P(adopted ≤30 days).
- **Bot filter:** six session features (pace, repetition, account age, profile
  completeness, donation outlier score) → P(bot). Session logs are *synthetic* (no
  clickstream exists in the starter data; disclosed in the notebook) with 12%
  human-mimicking bots so the AUC ceiling is honest.

Method: mean baselines first, then Ridge/logistic vs histogram gradient boosting under
5-fold CV, final model selected by CV (not by hunch). Permutation importance drives the
app's tips. Error analysis is per-class and per pet type; extreme buckets are hardest
(same-day MAE ≈2.4), which is why the app shows a window + probability, never a promised day.

Headline results on the **real** starter files (14,993 adoption profiles; 9,912 pawpularity
photos), 5-fold CV: **Pawpularity from metadata flags alone: R² ≈ 0.00** (RMSE 20.6 =
mean-baseline; the 12 flags carry almost no signal by themselves — in the original contest
the images did). **Adoption speed: R² 0.13, MAE 0.92 buckets, 83% within one bucket.**
**Fast adoption (≤30d): AUC 0.68.** Bot filter (synthetic logs): holdout AUC 0.98.
We present these modest numbers plainly: the product value is ranking concrete fixes,
giving donors a transparent score, and doing it for ~US$0.12 per 1,000 users — not oracle
prediction. Extreme speed buckets are hardest (same-day MAE ≈2.4; per-class table in the
notebook), and several raw associations (fee, sterilization) vanish or reverse after
confounding — we quote only multivariate CV results.

## Unit economics (docs/COST_MODEL.md; live sliders on the Dashboard page)

Four small classical models cached in memory, zero paid API calls. Budgeted
pessimistically at US$0.02 per 1,000 predictions: **≈US$0.12 hosting+inference per
1,000 users/month** on free-tier hosting, ≈US$0.82 at 10,000 users on a US$7 container.
Against that, even a conservative 1% donor rate (10 × RM20) plus 0.5% Pro uptake raises
≈RM260 ≈ US$62 per 1,000 users — costs are a rounding error; conversion and trust are
the real constraints. Gateway fees sit inside the 92/5/3 split; human moderation costs
are PetFinder.my operating costs, excluded from the compute figure and stated as such.

## Limitations

Lexicon sentiment is cruder than TextBlob (free/instant by design); detailed breed/state
one-hots are deliberately omitted so unseen judge inputs cannot break scoring (next
experiment); ordinal AdoptionSpeed is modelled as regression, hence windows; photo flags
are user-ticked (sharpness-assisted) and metadata-only pawpularity is weak (flags are
correlated — Blur=1 forces Eyes=0 — so what-if gains are associations, not causes; an
image model is the obvious extension); bot logs are synthetic and "low-and-slow" mimics
remain partly undetectable — hence login, daily caps and payout review in production;
payments are simulated. If the notebook is run without the starter files it falls back to
documented synthetic data with identical columns and says so in its output.

## Links

Live demo: https://furgood-booster.streamlit.app/ · GitHub:
https://github.com/Fares7-coder/petfinder-ai-fur-good · Demo video (≤3 min):
https://youtu.be/4a8bgb4xijk · Kaggle writeup:
https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/furgood-booster-better-listings-funded-pets-fa
Demo shelter code for Pro (judges): `SHELTER2027` — shown in the app UI; no credentials
or API keys are needed anywhere in this demo.
