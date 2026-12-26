# Solo plan — ~2 hrs/week to 28 Feb 2027

Code, notebook, tests and draft docs already exist in this repo. Remaining work
is mostly real-data reruns, deployment and media. Each week = one 2-hour session.

| Week | Session goal | Done when |
|---|---|---|
| 1 (late Dec) ✅ DONE 2026-12-26 | Real `train.csv` files obtained into `data/real/` (byte-identical GitHub mirrors of Kaggle files, SHA-256 verified — see DATA_SETUP.md); retrained. Real CV: speed R² 0.13, fast AUC 0.68, metadata Pawpularity R² ≈ 0. Fixed Type encoding (1=dog) found via breed_labels.csv. | `models/metrics.json` says `real` for both tasks |
| 2 | Notebook executed on real data locally ✅ (re-run on Kaggle with originals attached at submission time); writeup metrics updated ✅; remaining: Kaggle-side run. | Notebook runs clean on Kaggle; writeup numbers updated |
| 3 | Deploy to Streamlit Community Cloud; incognito + mobile-width test; fix any path/widget issues. | Public URL works with no credentials |
| 4 | GitHub public repo (MIT licence), screenshots of 5 pages, finalise `docs/cover.png`. | Repo + media ready |
| 5 | Record video per VIDEO_SCRIPT.md (2 takes), YouTube unlisted + captions. | Video ≤3:00, link verified |
| 6 | Kaggle Writeup assembled (810-word draft + real results), notebook attached publicly, all links pasted. | Draft complete, checklist ticked |
| 7 | Buffer: judge walkthrough — hand the URL to a friend, watch where they get stuck, fix top friction. | Friend completes all 5 flows unaided |
| 8 (mid-Feb) | Submit early; re-check links weekly until 28 Feb; keep demo online through Apr judging. | Submitted + verified |

Stretch (only if weeks 1–2 finish early): breed/state one-hot experiment with CV
vs shipped features; automated Blur detection from uploaded photo already partially
present (sharpness check) — extend to eyes/face only if a tiny CPU model fits the
cost story. Do not add paid APIs at any point: the Budget case depends on it.
