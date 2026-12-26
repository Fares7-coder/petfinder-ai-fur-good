# Submission checklist — PetFinder.my AI Fur Good (one Writeup per team of ≤5)

Deadline: **28 Feb 2027, 23:59 UTC**. Unsubmitted drafts are NOT judged.

## Before submitting (in order)

- [ ] Drop real `train.csv` files into `data/real/` (see DATA_SETUP.md), re-run
      `python scripts/train_models.py`, confirm `models/metrics.json` says `real`.
- [ ] Re-run `notebooks/furgood_booster_notebook.ipynb` on Kaggle (attach both
      starter datasets as notebook inputs) or locally; paste headline metrics into
      `docs/WRITEUP.md` (remove every `REPLACE-AFTER-REAL-DATA-RUN` / synthetic caveat
      that no longer applies; keep the honest limitations).
- [ ] Deploy the Streamlit app (Streamlit Community Cloud is free): repo must contain
      `streamlit_app.py` + `requirements.txt`. Test the public URL in incognito on a
      phone-sized window. Confirm it stays up (judging runs to ~30 Apr 2027).
- [ ] Push the repo to a **public GitHub** repo (no `data/real/`, no secrets;
      `.gitignore` already covers both). Add MIT licence file.
- [ ] Record the ≤3:00 video per VIDEO_SCRIPT.md; upload to YouTube (unlisted OK),
      enable captions, verify the link plays incognito.
- [ ] Capture Media Gallery assets: cover image (`docs/cover.png`), screenshots of
      all 5 pages, video thumbnail.
- [ ] On Kaggle: create the Writeup from `docs/WRITEUP.md` (≤1,500 words; currently
      ~810 — add real-data results), attach the **public** notebook under Project
      Files, add Media Gallery, paste live-demo + GitHub + video links.
- [ ] Final incognito pass: open every link in the submitted Writeup; score a fresh
      profile; donate (sandbox); claim points human-paced and bot-paced; check the
      Dashboard cost sliders. Then **Submit** (not just save draft).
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
