"""Build notebooks/furgood_booster_notebook.ipynb from the app's own code.

The notebook is deliberately SELF-CONTAINED (no `import furgood`): on Kaggle
it searches /kaggle/input for the two starter datasets by their target
columns, falls back to data/real/ locally, and finally to documented
synthetic generators with identical column names. Feature code is injected
verbatim from furgood/features.py + furgood/synthetic.py so the validated
pipeline and the deployed app cannot drift apart.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
features_src = (ROOT / "furgood" / "features.py").read_text(encoding="utf-8")
synthetic_src = (ROOT / "furgood" / "synthetic.py").read_text(encoding="utf-8")
# De-relative the synthetic module for notebook use (names already defined).
synthetic_src = synthetic_src.replace(
    "from .features import PHOTO_FLAGS, description_sentiment\n", "")
synthetic_src = synthetic_src.replace(
    '"""Synthetic demo data', '"""Synthetic demo data (inlined verbatim from furgood/synthetic.py)')

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}

def md(text): nb.cells.append(nbf.v4.new_markdown_cell(text))
def code(text): nb.cells.append(nbf.v4.new_code_cell(text))

md("""# FurGood Booster - data science behind the fundraising system
**PetFinder.my AI Fur Good hackathon.** This notebook is the reproducible evidence behind the live Streamlit demo.

**What the product does:** ML scores a pet listing's cover photo (Pawpularity, 0-100) and expected adoption speed, ranks concrete fixes, and that score is shown to donors/sponsors who fund the pet's care. A separate bot filter protects community-action points.

**Reproduce it:** run all cells. The notebook finds the real starter datasets on Kaggle (`/kaggle/input`, matched by target column) or in `data/real/` locally. If neither exists it falls back to *documented synthetic data with identical column names* so judges can still run every cell end-to-end - `DATA_SOURCE` below always says which mode ran. No scraping of PetFinder.my is used anywhere.

**Models:** classical ML only (Ridge/logistic vs histogram gradient boosting, chosen by CV). No paid APIs - a prediction is milliseconds of CPU, which is the core of our near-zero-cost claim.""")

code("""import glob, math, re
import numpy as np, pandas as pd
pd.set_option('display.width', 120)

def find_by_target(target, roots):
    \"\"\"Find a starter CSV by its target column (both datasets ship a train.csv).\"\"\"
    for root in roots:
        for path in glob.glob(root + '/**/*.csv', recursive=True):
            try:
                head = pd.read_csv(path, nrows=0)
            except Exception:
                continue
            if target in head.columns:
                return path
    return None

roots = ['/kaggle/input', 'data/real', '../data/real', '.', '..']
adoption_path = find_by_target('AdoptionSpeed', roots)
pawpularity_path = find_by_target('Pawpularity', roots)
print('adoption:', adoption_path)
print('pawpularity:', pawpularity_path)""")

md("## 1. Feature engineering (inlined verbatim from the deployed app)\n"
   "Same functions `furgood/features.py` uses in production, so notebook validation == app behaviour. "
   "Adoption features are built from the real train.csv columns (Type/Age/Fee/Vaccinated/.../Description); "
   "sentiment is a dependency-free lexicon score (a deliberate cost choice vs TextBlob - see Limitations).")

code(features_src.split('"""', 2)[2] if features_src.startswith('"""') else features_src)

md("## 2. Data - real starter files if present, else documented synthetic fallback")
code(f'''{synthetic_src}

if adoption_path:
    adoption = pd.read_csv(adoption_path); adoption_source = adoption_path
else:
    adoption = make_adoption(); adoption_source = 'SYNTHETIC fallback (shaped like real train.csv) - see Limitations'
if pawpularity_path:
    pawpularity = pd.read_csv(pawpularity_path); pawpularity_source = pawpularity_path
else:
    pawpularity = make_pawpularity(); pawpularity_source = 'SYNTHETIC fallback (shaped like real train.csv) - see Limitations'
bot_logs = make_bot_logs()
print('Adoption:', adoption_source, adoption.shape)
print('Pawpularity:', pawpularity_source, pawpularity.shape)
print('Bot logs (always synthetic):', bot_logs.shape)
adoption[['Type','Age','Fee','Vaccinated','Health','PhotoAmt','AdoptionSpeed']].describe().round(1)''')

md("""## 3. EDA - what actually drives the targets?

Questions: (a) which photo flags move Pawpularity most (mean score when flag on vs off)?
(b) how does AdoptionSpeed distribute, and how do fee and health relate to it?
(c) are description length/sentiment associated with faster adoption (group means)?""")

code("""flag_effects = []
for f in PHOTO_FLAGS:
    if f in pawpularity.columns:
        on = pawpularity.loc[pawpularity[f] == 1, 'Pawpularity'].mean()
        off = pawpularity.loc[pawpularity[f] == 0, 'Pawpularity'].mean()
        flag_effects.append({'flag': f, 'mean_on': round(on, 1), 'mean_off': round(off, 1), 'delta': round(on - off, 1)})
print(pd.DataFrame(flag_effects).sort_values('delta', ascending=False).to_string(index=False))
print()
print('AdoptionSpeed distribution:'); print(adoption['AdoptionSpeed'].value_counts().sort_index())
print()
print('Mean AdoptionSpeed by Fee quartile:'); print(adoption.groupby(pd.qcut(adoption['Fee'].fillna(0), 4, duplicates='drop'), observed=True)['AdoptionSpeed'].agg(['mean','count']).round(2))
print()
print('Mean AdoptionSpeed by Health:'); print(adoption.groupby('Health')['AdoptionSpeed'].agg(['mean','count']).round(2))
print()
print('Mean AdoptionSpeed by Vaccinated (1=yes):'); print(adoption.groupby('Vaccinated')['AdoptionSpeed'].agg(['mean','count']).round(2))""")

code("""adoption_X = pd.DataFrame([build_adoption_features(r) for r in adoption.to_dict('records')])[ADOPTION_FEATURES]
print('Adoption feature means by speed class (fast -> slow should fall/rise monotonically for good features):')
print(adoption_X.assign(speed=adoption['AdoptionSpeed'].values).groupby('speed')[['photo_amt','video_amt','desc_words_log','desc_sentiment','fee_log','vaccinated_yes']].mean().round(2))""")

md("""## 4. Pawpularity model - baselines first, then CV model selection

We compare a mean baseline, Ridge (linear) and HistGradientBoosting with 5-fold CV, and *select by CV RMSE* - the deployed app uses whichever wins on the data actually trained. Permutation importance then tells rescuers which flags matter, which is exactly what powers the app's fix suggestions.

**Headline finding on the real data (not a bug):** the 12 hand-labelled metadata flags alone explain almost none of the Pawpularity variance (CV R-squared ~ 0). In the original contest the *images* carried the signal. Our app therefore presents Pawpularity as a weak composition check (small what-if gains are honest), and weights the composite Booster score 30/70 toward the adoption model, which does validate (next section).""")
code("""from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

flags_present = [c for c in PHOTO_FLAGS if c in pawpularity.columns]
Xp = pawpularity[flags_present].fillna(0).astype(float)
yp = pawpularity['Pawpularity'].astype(float)
cv = KFold(5, shuffle=True, random_state=42)

def reg_report(name, y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    print(f"{name}: RMSE={rmse:.2f} MAE={mean_absolute_error(y_true, y_pred):.2f} R2={r2_score(y_true, y_pred):.3f}")
    return rmse

base_rmse = reg_report('mean baseline ', yp, np.full_like(yp, yp.mean(), dtype=float))
ridge_factory = lambda: Pipeline([('s', StandardScaler()), ('m', Ridge(alpha=1.0))])
hgb_factory = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=42)
ridge_cv = cross_val_predict(ridge_factory(), Xp, yp, cv=cv)
hgb_cv = cross_val_predict(hgb_factory(), Xp, yp, cv=cv)
ridge_rmse = reg_report('ridge (CV)    ', yp, ridge_cv)
hgb_rmse = reg_report('hgb (CV)      ', yp, hgb_cv)
best_name = 'ridge' if ridge_rmse <= hgb_rmse else 'hgb'
print('Selected by CV:', best_name)
paw_model = (ridge_factory() if best_name == 'ridge' else hgb_factory()).fit(Xp, yp)
imp = permutation_importance(paw_model, Xp, yp, n_repeats=5, random_state=42, scoring='neg_root_mean_squared_error')
print(pd.Series(imp.importances_mean, index=flags_present).sort_values(ascending=False).round(2).to_string())
print()
print('Error by true-score band (MAE):')
band = pd.qcut(yp, 4)
print(pd.DataFrame({'band': band, 'err': np.abs(yp - (ridge_cv if best_name=='ridge' else hgb_cv))}).groupby('band', observed=True)['err'].mean().round(2).to_string())""")

code("""# What-if demo: the app's Pro ranking = predict with each single flag flipped to its better state.
good_state = {f: (0 if f in PHOTO_FLAGS_NEGATIVE else 1) for f in PHOTO_FLAGS}
base_flags = {'Subject Focus':1,'Eyes':0,'Face':0,'Near':0,'Blur':1}
def paw_predict(flags):
    row = pd.DataFrame([build_pawpularity_features(flags)])[flags_present]
    return float(paw_model.predict(row)[0])
base = paw_predict(base_flags)
print(f'Weak listing pawpularity: {base:.1f}')
for f in flags_present:
    if (1 if base_flags.get(f) else 0) != good_state[f]:
        trial = dict(base_flags); trial[f] = good_state[f]
        print(f'  fix {f:16s} -> {paw_predict(trial):.1f}  (gain {paw_predict(trial)-base:+.1f})')""")

md("""## 5. Adoption-speed model + fast-adoption classifier

AdoptionSpeed is ordinal (0=same day ... 4=>90d). We model it as regression (for an expected window) and derive P(adopted <=30 days) via a classifier - the two numbers donors/rescuers actually see. Same discipline: mean baseline, Ridge/logistic vs HGB, 5-fold CV selection.""")
code("""from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ya = adoption['AdoptionSpeed'].astype(float)
ya_fast = (ya <= 2).astype(int)
reg_report('mean baseline ', ya, np.full(len(ya), ya.mean()))
speed_ridge = lambda: Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler()), ('m', Ridge(alpha=1.0))])
speed_cv_ridge = cross_val_predict(speed_ridge(), adoption_X, ya, cv=cv)
r2_ = reg_report('ridge (CV)    ', ya, speed_cv_ridge)
speed_cv_hgb = cross_val_predict(hgb_factory(), adoption_X, ya, cv=cv)
r3_ = reg_report('hgb (CV)      ', ya, speed_cv_hgb)
speed_best = 'ridge' if r2_ <= r3_ else 'hgb'
print('Selected speed model:', speed_best)
speed_model = (speed_ridge() if speed_best=='ridge' else hgb_factory()).fit(adoption_X, ya)
imp2 = permutation_importance(speed_model, adoption_X, ya, n_repeats=5, random_state=42, scoring='neg_root_mean_squared_error')
print(pd.Series(imp2.importances_mean, index=ADOPTION_FEATURES).sort_values(ascending=False).round(3).to_string())

fast_hgb = lambda: Pipeline([('i', SimpleImputer(strategy='median')), ('m', HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=42))])
fast_logit = lambda: Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler()), ('m', LogisticRegression(max_iter=1000))])
p_hgb = cross_val_predict(fast_hgb(), adoption_X, ya_fast, cv=5, method='predict_proba')[:,1]
p_log = cross_val_predict(fast_logit(), adoption_X, ya_fast, cv=5, method='predict_proba')[:,1]
print(f'Fast-adoption AUC  hgb={roc_auc_score(ya_fast, p_hgb):.3f}  logit={roc_auc_score(ya_fast, p_log):.3f}')
fast_best = 'hgb' if roc_auc_score(ya_fast, p_hgb) >= roc_auc_score(ya_fast, p_log) else 'logit'
print('Selected fast model:', fast_best)
fast_model = (fast_hgb() if fast_best=='hgb' else fast_logit()).fit(adoption_X, ya_fast)""")

code("""# Error analysis: where does the speed model struggle?
pred_speed = speed_cv_hgb if speed_best=='hgb' else speed_cv_ridge
err = pd.DataFrame({'true': ya, 'pred': np.clip(np.round(pred_speed),0,4), 'is_dog': adoption_X['is_dog']})
print('MAE by true speed class:'); print(err.assign(ae=np.abs(err['true']-err['pred'])).groupby('true')['ae'].mean().round(2).to_string())
print(); print('Exact-bucket accuracy:', round(float((err['true']==err['pred']).mean()),3), ' within-one-bucket:', round(float((np.abs(err['true']-err['pred'])<=1).mean()),3))
print(); print('MAE by pet type:'); print(err.assign(ae=np.abs(err['true']-err['pred'])).groupby('is_dog')['ae'].mean().round(2).to_string())
print()
print('Reading: extreme buckets are hardest (same-day class MAE ~2.4: the model regresses to the middle, and same-day adoption depends on adopter traffic we cannot see at listing time). Within-one-bucket accuracy is the honest headline; the app shows a window + probability, never a single promised day.')""")

md("""## 6. Bot/abuse filter for community points

No clickstream exists in the starter datasets, so session logs are *synthetic and labelled as such*: humans are slow/varied; bots burst, repeat actions, visit many pets, and start from new thin profiles. 12% of bots are 'low-and-slow' human mimics, capping achievable AUC honestly. In production this sits behind login + daily cap + CAPTCHA-on-burst; the classifier is one layer, not the whole defence.""")
code("""from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
Xb = pd.DataFrame([build_bot_features(r) for r in bot_logs.to_dict('records')])[BOT_FEATURES]
yb = bot_logs['is_bot'].astype(int)
Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, random_state=42, stratify=yb)
bot_model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=42).fit(Xtr, ytr)
p_bot = bot_model.predict_proba(Xte)[:,1]
print(f'Bot-filter holdout AUC: {roc_auc_score(yte, p_bot):.3f}')
print('Confusion at 0.5 threshold (rows=true human/bot, cols=pred human/bot):')
print(confusion_matrix(yte, (p_bot>=0.5).astype(int)))
print(f'Of {int(yte.sum())} holdout bots, caught: {int(((p_bot>=0.5)&(yte==1)).sum())}; humans wrongly blocked: {int(((p_bot>=0.5)&(yte==0)).sum())} of {int((yte==0).sum())}')""")

md("""## 7. Limitations - stated plainly

1. **Synthetic fallback:** if this notebook ran without the real starter files, `DATA_SOURCE` above says SYNTHETIC. Synthetic generators use documented latent weights shaped like the real columns; they prove the pipeline and app flows, but **all headline metrics must be re-read after a real-data run**. The app banner shows the mode to judges.
2. **Lexicon sentiment** replaces TextBlob (weighted in the original competition's `sentiment.csv`): free and instant, but cruder on sarcasm/negation and Malay/Chinese mixed text.
3. **No detailed breed/state one-hots** (only mixed-breed and name-present flags): deliberately skipped for robustness on fresh inputs (a judge-typed breed we never saw must not break scoring). Adding them is the obvious next experiment - we expect a modest gain, especially State.
4. **Ordinal targets as regression** is an approximation; predicted windows are shown as ranges/probabilities for that reason.
5. **Metadata-only Pawpularity is weak (real-data finding, section 4):** flags are correlated (Blur=1 forces Eyes=0 in the source data), so single-flag what-if gains are small associations, not causal effects. An image model trained on the photos is the obvious extension - deliberately out of scope for the near-zero-cost deployment story.
6. **Univariate traps:** several raw associations reverse or vanish multivariately (e.g. sterilized/vaccinated pets look slower raw, likely confounded by type/age/rescuer). We report CV/multivariate results and never quote raw group means as effects.
7. **Photo flags are user-reported** in the app (the dataset's flags were human-annotated). We assist with a sharpness check for Blur; automated flag detection (face/eye models) is future work and would still run client-side/small.
8. **Bot logs are synthetic** - no real PetFinder clickstream was available (and none was scraped, per rules). Threshold 0.5 is a demo choice; production would tune for false-positive cost to real users.
9. **Payments are simulated.** Production needs a licensed Malaysian gateway, verified shelter payout accounts, and refund/chargeback handling - budgeted in the cost model, not faked here.

## 8. Deployment economics (summary)

Four small classical models, cached in memory, CPU-only, zero paid API calls. The app's Dashboard page computes cost per 1,000 users live (hosting slider: US$0 free tier by default); even pessimistic inference pricing is <1% of expected funds raised at an 8% donor rate. Full workings in the repo `docs/COST_MODEL.md` and the writeup.

## 9. Save artefacts

Run `scripts/train_models.py` in the repo to persist `models/*.joblib` + `models/metrics.json` (the exact bundles the Streamlit app loads). On Kaggle, download this notebook's outputs or re-run that script in the repo environment.""")

code("""import json
summary = {
  'adoption_source': str(adoption_source), 'pawpularity_source': str(pawpularity_source),
  'pawpularity_selected': best_name, 'adoption_speed_selected': speed_best, 'fast_selected': fast_best,
  'pawpularity_rmse_cv': round(float(min(ridge_rmse, hgb_rmse)), 2),
  'speed_rmse_cv': round(float(min(r2_, r3_)), 3),
  'fast_auc_cv': round(float(max(roc_auc_score(ya_fast, p_hgb), roc_auc_score(ya_fast, p_log))), 3),
  'bot_auc_holdout': round(float(roc_auc_score(yte, p_bot)), 3),
}
print(json.dumps(summary, indent=2))
print('Note: persist production bundles with scripts/train_models.py (same factories, CV-selected).')""")

out = ROOT / "notebooks" / "furgood_booster_notebook.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(out))
print("Wrote", out, "cells:", len(nb.cells))
