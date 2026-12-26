# Operating cost & margin — per 1,000 active users

The live version of this table is the **Dashboard and costs** page (adjustable sliders).
All figures US$ unless stated; RM4.2 ≈ US$1 illustrative.

## Why costs are near-zero (Budget Deployment Award case)

- Four small **classical models** (Ridge/logistic or histogram gradient boosting,
  CV-selected) loaded once into memory. A prediction is a few ms of CPU — no LLM,
  no paid API, nothing per-call billed.
- **No per-user external calls**: sentiment is a built-in lexicon, photo sharpness
  is a 10-line NumPy check.
- Hosting: free tier (Streamlit Community Cloud) for the demo; production could run
  on a single small container (~US$7–25/month flat, not per-user).
- We deliberately budget a **pessimistic** US$0.02 per 1,000 predictions
  (6 predictions/user/month → US$0.12 per 1,000 users) — real marginal cost is lower.

## Funds per 1,000 users under three conversion scenarios

| Scenario | Donors | Avg gift | Pro buyers × RM12 | Funds / 1,000 users | ≙ US$ |
|---|---|---|---|---|---|
| Conservative | 1% (10) | RM20 | 0.5% (5) → RM60 | RM260 | ~$62 |
| Base (dashboard default) | 8% (80) | RM30 | 3% (30) → RM360 | RM2,760 | ~$657 |
| Optimistic | 12% (120) | RM40 | 5% (50) → RM600 | RM5,400 | ~$1,286 |

## Costs per 1,000 users

| Scale | Hosting (flat/mo) | Hosting per 1,000 users | Inference per 1,000 users | Total per 1,000 |
|---|---|---|---|---|
| 1,000 users | $0 free tier | $0.00 | $0.12 | **$0.12** |
| 10,000 users | $7 small container | $0.70 | $0.12 | **$0.82** |
| 100,000 users | $25–50 container | $0.25–0.50 | $0.12 | **~$0.40–0.62** |

Even the conservative scenario clears costs by >50×; the binding constraint is
conversion and trust, not compute. Honest caveats: (1) payment-gateway fees (~3%)
are taken from the donation split (92/5/3), not ignored; (2) human costs —
shelter onboarding, payout review, support — are real operating costs for
PetFinder.my but are not hosting/inference and are excluded from this per-1,000
compute figure; (3) free-tier hosting has resource limits, hence the paid rows.

## Pricing logic (Premium Feature Award)

- **Pro RM12 (~US$2.99) per pet listing**: ranked fix list + predicted gains.
  Priced below one missed adoption's feed/vet cost; shelters/rescuers sharing a
  PetFinder.my account get it free (demo code path exists).
- **Donations**: donor-chosen RM10–250 presets anchored to a named pet with a
  visible care goal — concreteness is the conversion mechanism.
- **Sponsor pool**: RM0.05/verified point, RM500/day cap in the demo — sponsors
  buy verified engagement, not raw clicks (bot filter blocks farm traffic).
