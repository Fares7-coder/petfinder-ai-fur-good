# Submission checklist — PetFinder.my AI Fur Good (one Writeup per team of ≤5)

Deadline: **28 Feb 2027, 23:59 UTC**. Unsubmitted drafts are NOT judged.

## Before submitting (in order)

- [x] Real `train.csv` files in `data/real/` (verified mirrors, DATA_SETUP.md);
      retrained — `models/metrics.json` says `real` for both tasks.
- [x] Notebook executed on real data locally with zero errors; real headline metrics
      in `docs/WRITEUP.md`. (Re-run once on Kaggle with originals attached at submit time.)
- [x] Deployed: https://furgood-booster.streamlit.app/ (Streamlit Community Cloud,
      from this repo's `main` @ `streamlit_app.py`; verified live render + Real-data
      banner). Keep it online through judging (~30 Apr 2027).
- [x] Public GitHub repo: https://github.com/Fares7-coder/petfinder-ai-fur-good
      (no `data/real/`, no secrets; MIT licence included).
- [x] Demo video built (`docs/demo_video.mp4`, 1:47, TTS + captions) and published:
      https://youtu.be/4a8bgb4xijk (Public — Kaggle's validator requires a fetchable
      video; re-recording with own voice per VIDEO_SCRIPT.md is optional polish).
- [x] Media Gallery assets ready: cover (`docs/cover.png`), 7 screenshots
      (`docs/screenshots/01–07_*.png`, from `scripts/capture_screenshots.py`).
- [ ] On Kaggle: create the Writeup from `docs/WRITEUP.md` (≤1,500 words; currently
      ~810 — add real-data results), attach the **public** notebook under Project
      Files, add Media Gallery, paste live-demo + GitHub + video links.
- [x] Final pass over every link (demo, GitHub, video, notebook attachment) in the
      live browser session, then **Submitted on Kaggle 2026-12-27**:
      https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/furgood-booster-better-listings-funded-pets-fa
      (checklist 7/7; editable until 1 Mar 2027 01:59 GMT+2).
- [ ] After the deadline: attached notebook becomes public automatically — ensure no
      credentials/secrets in it (there are none by design). Keep demo + video online
      through judging. No judge-only credentials are needed (demo is public);
      the Pro shelter code is printed in the UI for judges.

## Rules reminders

- One submission per team; team ≤5; mergers only before the merger deadline.
- Never scrape/crawl/query live PetFinder.my — we don't; demo pets are synthetic.
- Digital fundraising only; payments simulated in the demo (production gateway noted).
- External data: only the starter datasets are used for the two headline models;
  bot logs are documented synthetic data generated in-repo.
- If (hopefully) you win: release winner code under MIT/Apache-2.0 + doc under CC BY 4.0,
  deliver reproducible training/inference code + environment description to the sponsor.
