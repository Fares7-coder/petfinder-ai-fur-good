# Submission checklist — PetFinder.my AI Fur Good (one Writeup per team of ≤5)

Deadline: **28 Feb 2027, 23:59 UTC**. Unsubmitted drafts are NOT judged.

## Before submitting (in order)

- [x] Real `train.csv` files in `data/real/` (verified mirrors, DATA_SETUP.md);
      retrained — `models/metrics.json` says `real` for both tasks.
- [x] Notebook executed on real data locally with zero errors; real headline metrics
      in `docs/WRITEUP.md`. (Re-run once on Kaggle with originals attached at submit time.)
- [ ] Deploy the Streamlit app (Streamlit Community Cloud is free): repo must contain
      `streamlit_app.py` + `requirements.txt` (both committed). Test the public URL in
      incognito on a phone-sized window. Confirm it stays up (judging ~30 Apr 2027).
      ← needs the owner's GitHub login (OAuth) — the only manual step.
- [ ] Push this repo to a **public GitHub** repo (no `data/real/`, no secrets;
      `.gitignore` already covers both; MIT licence included; local git history ready:
      `git push` after adding the remote). ← needs the owner's GitHub login.
- [x] Demo video built: `docs/demo_video.mp4` (1:47, TTS narration + burned captions;
      `scripts/build_video.py`). Upload to YouTube (unlisted OK), enable captions,
      verify the link plays incognito. ← upload needs the owner's Google login;
      re-recording with own voice per VIDEO_SCRIPT.md is optional polish.
- [x] Media Gallery assets ready: cover (`docs/cover.png`), 7 screenshots
      (`docs/screenshots/01–07_*.png`, from `scripts/capture_screenshots.py`).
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
