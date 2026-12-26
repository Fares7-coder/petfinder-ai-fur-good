# Data setup — swap synthetic demo data for the real starter datasets

Our models need **only the two tabular CSVs** (the 3.52 GB of photos are not
required: Pawpularity modelling uses the 12 human-annotated photo flags, and
Adoption modelling uses profile/text fields).

## Steps

1. On Kaggle, open the competition's **Data** tab and download:
   - PetFinder.my Adoption Prediction → `train.csv` (14,993 rows; must contain `AdoptionSpeed`)
   - PetFinder.my Pawpularity Contest → `train.csv` (9,912 rows; must contain `Pawpularity`)
   - Kaggle CLI alternative: `kaggle competitions download -c <competition-slug> -f train.csv`
     (you need your own Kaggle API token in `~/.kaggle/kaggle.json`; never commit it).
2. Save them as:
   ```
   data/real/adoption_train.csv
   data/real/pawpularity_train.csv
   ```
   (`data/real/` is gitignored — competition data must not be redistributed.)
   Any `.csv` in that folder whose header contains `AdoptionSpeed` / `Pawpularity`
   is auto-detected, so exact filenames are flexible.
3. Re-train and verify the banner flips:
   ```bash
   python scripts/train_models.py
   ```
   `models/metrics.json` `data_sources` should say `real (...)` for both tasks.
4. Re-run the notebook on Kaggle (it auto-finds both datasets under `/kaggle/input`
   by target column) or locally. (Done locally 2026-12-26: notebook executed on the
   real files with zero errors; `docs/WRITEUP.md` already carries the real metrics.
   Re-run on Kaggle with the originals attached at submission time.)

## Provenance of the copies currently in data/real/ (obtained 2026-12-26)

The canonical source is Kaggle (the two starter competitions above). Kaggle API
access needs the account owner's token, so these working copies were fetched from
**public GitHub mirrors of the same Kaggle files** and verified before use:

| File | Mirror sources (independent) | SHA-256 | Rows |
|---|---|---|---|
| `adoption_train.csv` (6,690,166 B) | `Sharronlav/ML----Classification` and `Conrad-WS/Petfinder.com-Adoption-Time-Predictor` — **byte-identical** | `589f0edc5cac690b64e123528025f7a5a571ffa096f620260187917b1c7c6e2b` | 14,993 |
| `pawpularity_train.csv` (594,740 B) | `camilo-avendano1/Pawpularity` and `reynardnathanael/pawpularity` — **byte-identical** | `e4abd43ce55f42388d3bcb9cfcb97168c6a3387aa8dd694da1d3bf1bfac65d0c` | 9,912 |

Integrity checks passed: exact expected row counts (14,993 / 9,912), expected
columns/targets, unique IDs, Pawpularity in 1–100, and the documented rule
"Blur=1 ⇒ Eyes=0" holds with zero violations. **Type encoding verified against
`breed_labels.csv`: Type 1 = dog, Type 2 = cat** (an early draft had this backwards).
These files stay local and gitignored — never redistributed. For final Kaggle
provenance, re-attach the originals from the competition Data tab when submitting
(the notebook auto-finds Kaggle copies under `/kaggle/input` first).

## Column expectations (real files)

- **Adoption** train.csv: `Type, Age, Gender, Fee, Vaccinated, Dewormed, Sterilized,
  Health, Quantity, MaturitySize, FurLength, PhotoAmt, VideoAmt, Description, AdoptionSpeed`
  — all handled by `furgood/features.py:build_adoption_features`. Missing/odd values
  degrade gracefully (medians/zeros), so partial files still train.
- **Pawpularity** train.csv: the 12 flags in `PHOTO_FLAGS` plus `Pawpularity`.
- **Bot logs**: no real clickstream exists in the starter data, so these stay
  synthetic and labelled as such everywhere. Do not scrape PetFinder.my for click
  data — the rules prohibit it and the demo must not depend on it.

## Optional enrichment if time permits

Breed/State one-hot features, `VideoAmt`-interaction terms, and TextBlob sentiment
(vs our lexicon) are the highest-value next experiments. Each must be validated by
CV against the shipped feature set before adoption; note expected gains honestly
in the writeup limitations either way.
