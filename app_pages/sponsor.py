import random
import string

import streamlit as st

from furgood.predict import booster_score, predict_adoption, predict_pawpularity
from furgood.synthetic import example_pets
from furgood.ui import load_models_cached

st.caption("Sponsor a named pet's food and vet care. Sandbox checkout only - "
           "the button below never charges anyone.")
models = load_models_cached()
pets = {p["name"]: p for p in example_pets()}

selected = st.segmented_control("Choose a pet to sponsor", list(pets),
                                default=st.session_state.selected_pet, key="pet_picker")
if selected:
    st.session_state.selected_pet = selected
pet = pets[selected]

paw = predict_pawpularity(models, pet["flags"])
adoption = predict_adoption(models, pet)
score = booster_score(paw, adoption["prob_fast_30d"])
session_raised = sum(d["amount"] for d in st.session_state.donations if d["pet"] == pet["name"])
raised = pet["raised_myr"] + session_raised

left, right = st.columns(2)
with left.container(border=True):
    st.markdown(f"### {pet['name']}")
    st.write(f"{pet['type']} · {pet['Age']} months · adoption fee RM{pet['Fee']:g}")
    st.write(pet["Description"])
    st.metric("Booster score", f"{score}/100", help="Higher = more visible profile, faster expected adoption")
    st.metric("P(adopted within 30 days)", f"{adoption['prob_fast_30d']:.0%}")
    st.progress(min(raised / pet["goal_myr"], 1.0),
                text=f"RM{raised:,.0f} raised of RM{pet['goal_myr']:,.0f} care goal")
with right.container(border=True):
    st.markdown("### Simulated checkout")
    preset = st.pills("Amount (RM)", [10, 25, 50, 100, 250], default=25)
    amount = st.number_input("Or enter amount (RM)", min_value=1, max_value=5000, value=preset or 25)
    donor = st.text_input("Donor name (shown on receipt)", value="Akind donor")
    message = st.text_area("Message to the shelter (optional)", height=70)
    monthly = st.toggle("Make this a monthly sponsorship (simulated recurrence)", value=False)
    fee_split = amount * 0.92
    st.caption(f"If real: RM{fee_split:,.2f} (92%) would reach {pet['name']}'s shelter for food/vet care; "
               "5% platform operations; 3% payment costs.")
    if st.button("Donate now - simulated checkout", icon=":material/volunteer_activism:", width="stretch",
                 type="primary"):
        ref = "PF-DEMO-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))
        st.session_state.donations.append(
            {"pet": pet["name"], "amount": float(amount), "donor": donor or "Anonymous",
             "monthly": bool(monthly), "ref": ref})
        st.success(
            f"Thank you, {donor or 'Anonymous'}! (Simulated) RM{amount:,.0f} sponsored for {pet['name']} "
            f"{'monthly' if monthly else 'once'}. Receipt {ref}. "
            + (f"Message noted: {message}" if message else ""),
            title="Donation recorded in this demo session")

st.caption("Production path (not implemented here): licensed Malaysian gateway such as Stripe/FPX, "
           "shelter payout accounts verified by PetFinder.my, and automated monthly mandates. "
           "No data is scraped from PetFinder.my - the pets above are synthetic examples.")
