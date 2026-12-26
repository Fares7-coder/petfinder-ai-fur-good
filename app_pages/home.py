import streamlit as st

from furgood.predict import booster_score, predict_adoption, predict_pawpularity
from furgood.synthetic import example_pets
from furgood.ui import data_banner, load_models_cached

st.caption("A fundraising add-on for PetFinder.my listings: better profiles adopt faster - "
           "and funded pets get adopted faster. ML connects the two.")
data_banner()

models = load_models_cached()
metrics = models.get("metrics", {})

st.subheader("How it works")
c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.markdown(":material/photo_camera: **1. Boost the listing (Premium feature)**")
    st.write("A rescuer scores a photo + profile. Classical ML predicts Pawpularity and "
             "adoption speed, then ranks the exact fixes worth making. Pro unlock: RM12 (~US$2.99) per pet; free for registered shelters/rescuers.")
with c2.container(border=True):
    st.markdown(":material/volunteer_activism: **2. Fund that pet (Impact)**")
    st.write("Donors sponsor a named pet's food/vet care through sandbox checkout. "
             "The booster score and expected adoption window are shown before donating, so giving feels concrete, not generic.")
with c3.container(border=True):
    st.markdown(":material/groups: **3. Act every day (Community)**")
    st.write("Verified clicks, shares and quiz completions earn Fur Points. A sponsor pool "
             "matches points to real money - and a bot filter blocks fake farming.")

st.subheader("Where the money goes (simulated sandbox - no real charges in this demo)")
st.markdown(
    "1. **Donor / Pro payment** → sandbox checkout.\n"
    "2. **Sponsor pool** → points verified by the bot filter unlock matching funds per pet.\n"
    "3. **Shelter / rescuer** → 92% to the pet's food & vet care, 5% platform operations, 3% payment costs "
    "(illustrative split, shown on every receipt).\n"
    "4. Production would use a licensed Malaysian payment gateway (e.g. Stripe/FPX) - deliberately out of scope here."
)

st.subheader("Demo pets - live model scores right now")
for pet in example_pets():
    paw = predict_pawpularity(models, pet["flags"])
    prob = predict_adoption(models, pet)["prob_fast_30d"]
    score = booster_score(paw, prob)
    col_name, col_score, col_goal = st.columns([2, 1, 2])
    col_name.markdown(f"**{pet['name']}** · {pet['type']} · age {pet['Age']} mo · fee RM{pet['Fee']:g}")
    col_score.metric("Booster score", f"{score}/100", help="30% pawpularity + 70% P(adopted in 30 days) - weights reflect validated signal strength (notebook sections 4-5)")
    session_raised = sum(d["amount"] for d in st.session_state.donations if d["pet"] == pet["name"])
    raised = pet["raised_myr"] + session_raised
    col_goal.progress(min(raised / pet["goal_myr"], 1.0),
                      text=f"RM{raised:,.0f} of RM{pet['goal_myr']:,.0f} care goal")

st.subheader("Validation headlines (from models/metrics.json - retrain on real data to refresh)")
if metrics:
    paw_m = metrics.get("pawpularity", {})
    ado_m = metrics.get("adoption", {})
    bot_m = metrics.get("bot_filter", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pawpularity R² (CV)", paw_m.get(f"{paw_m.get('selected_model','hgb')}_cv", {}).get("r2", "n/a"))
    m2.metric("Adoption-speed R² (CV)", ado_m.get("speed_hgb_cv", {}).get("r2", "n/a"))
    m3.metric("Fast-adoption AUC (CV)", ado_m.get("fast_logit_auc_cv", ado_m.get("fast_auc_cv", "n/a")))
    m4.metric("Bot-filter AUC (holdout)", bot_m.get("auc_holdout", "n/a"))
    st.caption(f"Data sources - Pawpularity: {metrics.get('data_sources', {}).get('pawpularity', 'n/a')} · "
               f"Adoption: {metrics.get('data_sources', {}).get('adoption', 'n/a')}. "
               "Full tables, baselines and error analysis are in the Kaggle notebook. "
               "This demo never scrapes PetFinder.my; all pets shown are synthetic examples.")
else:
    st.warning("No metrics file found yet. Run: python scripts/train_models.py", title="Models not trained")
