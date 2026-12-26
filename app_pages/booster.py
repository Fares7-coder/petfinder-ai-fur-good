import io

import pandas as pd
import streamlit as st

from furgood.features import PHOTO_FLAGS
from furgood.predict import (booster_score, photo_tips, predict_adoption,
                             predict_pawpularity, profile_tips, what_if_photo)
from furgood.ui import load_models_cached, photo_sharpness

st.caption("Score any pet photo + listing on fresh inputs. Free tier shows the top fix; "
           "Pro (simulated RM12, free for shelters) ranks every fix by predicted gain.")

models = load_models_cached()

with st.form("booster_form"):
    st.subheader("Pet profile")
    col_a, col_b, col_c = st.columns(3)
    pet_name = col_a.text_input("Pet name", value="Mika")
    pet_type = col_b.segmented_control("Pet type", ["Cat", "Dog"], default="Cat")
    age = col_c.number_input("Age (months)", min_value=0, max_value=360, value=8)

    col_d, col_e, col_f = st.columns(3)
    gender = col_d.selectbox("Gender", ["Female", "Male", "Mixed"], index=0)
    fee = col_e.number_input("Adoption fee (RM)", min_value=0, max_value=5000, value=120)
    health = col_f.selectbox("Health status", ["Healthy", "Minor issues", "Sick / needs care"], index=0)

    col_g, col_h, col_i = st.columns(3)
    vaccinated = col_g.segmented_control("Vaccinated", ["Yes", "No", "Not sure"], default="Yes")
    dewormed = col_h.segmented_control("Dewormed", ["Yes", "No", "Not sure"], default="Yes")
    sterilized = col_i.segmented_control("Sterilized / neutered", ["Yes", "No", "Not sure"], default="Yes")

    col_j, col_k, col_l = st.columns(3)
    photo_amt = col_j.number_input("Number of photos", min_value=0, max_value=50, value=6)
    video_amt = col_k.number_input("Number of videos", min_value=0, max_value=20, value=1)
    quantity = col_l.number_input("Pets in this listing", min_value=1, max_value=20, value=1)

    mixed_breed = st.segmented_control("Breed type", ["Mixed breed", "Single breed", "Not sure"], default="Not sure",
                                       help="Mixed-breed listings adopt slightly faster in the real data (a minor feature).")

    description = st.text_area(
        "Description", height=110,
        help="Paste the listing text exactly as a rescuer would write it. "
             "Length and tone (lexicon sentiment) are real model features.",
        placeholder="Friendly and playful rescue looking for a loving home...")

    st.subheader("Cover photo")
    uploaded = st.file_uploader("Upload a cover photo (optional)", type=["jpg", "jpeg", "png"],
                                help="We estimate sharpness to suggest the Blur flag. You confirm the flags below.")
    st.caption("Tick what the cover photo shows. Be honest - these 12 flags are the Pawpularity model's inputs.")
    flag_cols = st.columns(3)
    flags = {}
    for i, flag in enumerate(PHOTO_FLAGS):
        default = flag in {"Subject Focus", "Eyes", "Face", "Near"}
        flags[flag] = flag_cols[i % 3].checkbox(flag, value=default, key=f"flag_{flag}")

    submitted = st.form_submit_button("Score this profile", icon=":material/photo_camera:", width="stretch")

if submitted:
    # Compute once on submit, then persist in session_state: Pro unlock buttons
    # live outside the form, so their reruns must not wipe the results.
    photo_verdict, photo_error, image_bytes, image_caption = None, None, None, None
    if uploaded is not None:
        sharp = photo_sharpness(uploaded)
        if sharp is None:
            photo_error = "That file could not be read as an image. Scores below use the flags you ticked."
        else:
            image_bytes = uploaded.getvalue()
            image_caption = f"Uploaded cover photo ({sharp['width']}x{sharp['height']})"
            photo_verdict = ("Our sharpness check suggests this photo may be blurry - consider ticking Blur "
                             "and retaking it." if sharp["looks_blurry"] else
                             "Sharpness check looks good - no blur flag suggested.")

    yn = {"Yes": 1, "No": 2, "Not sure": 3}
    profile = {
        # Official encoding (breed_labels.csv): Type 1 = dog, 2 = cat.
        "Type": 1 if pet_type == "Dog" else 2, "Age": int(age),
        "Name": pet_name or "", "Breed1": 307,
        "Breed2": 315 if mixed_breed == "Mixed breed" else 0,
        "Gender": {"Male": 1, "Female": 2, "Mixed": 3}[gender],
        "Fee": float(fee), "Vaccinated": yn[vaccinated], "Dewormed": yn[dewormed],
        "Sterilized": yn[sterilized],
        "Health": {"Healthy": 1, "Minor issues": 2, "Sick / needs care": 3}[health],
        "Quantity": int(quantity), "PhotoAmt": int(photo_amt), "VideoAmt": int(video_amt),
        "MaturitySize": 2, "FurLength": 2, "Description": description,
    }
    paw = predict_pawpularity(models, flags)
    adoption = predict_adoption(models, profile)
    score = booster_score(paw, adoption["prob_fast_30d"])
    st.session_state.booster_results.append(
        {"name": pet_name or "Unnamed", "pawpularity": paw, "score": score})
    # The matching Fur Points are claimed on the Community page.
    st.session_state.last_booster = {
        "pet_name": pet_name or "the pet", "flags": dict(flags), "profile": profile,
        "paw": paw, "adoption": adoption, "score": score,
        "tips": photo_tips(flags) + profile_tips(profile),
        "photo_verdict": photo_verdict, "photo_error": photo_error,
        "image_bytes": image_bytes, "image_caption": image_caption,
    }

result = st.session_state.get("last_booster")
if result is not None:
    if result["photo_error"]:
        st.error(result["photo_error"], title="Unreadable photo")
    if result["image_bytes"]:
        st.image(io.BytesIO(result["image_bytes"]), caption=result["image_caption"],
                 alt=f"Uploaded cover photo of {result['pet_name']} submitted for scoring")
    if result["photo_verdict"]:
        st.info(result["photo_verdict"], title="Photo sharpness check")

    paw, adoption, score = result["paw"], result["adoption"], result["score"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Booster score", f"{score}/100", help="30% pawpularity + 70% P(adopted within 30 days) - weights reflect validated signal strength on the real data")
    m2.metric("Pawpularity score", f"{paw:.0f}/100",
              help="Metadata-only estimate. On the real data the 12 flags explain little variance on their own "
                   "(notebook §4) - treat gaps of a point or two as ties; the photo itself carries engagement.")
    m3.metric("P(adopted within 30 days)", f"{adoption['prob_fast_30d']:.0%}")
    m4.metric("Expected adoption window", adoption["speed_label"])
    st.progress(score / 100, text=f"Booster score {score}/100 - expected within ~{adoption['expected_days']} days")

    tips = result["tips"]
    st.subheader("Top fixes first (free)")
    if tips:
        for tip in tips[:3]:
            st.markdown(f"- {tip}")
    else:
        st.success("No major issues found - this profile is already strong on the features our models use.",
                   title="Looking good")

    st.subheader("Pro: every fix ranked by predicted gain")
    if st.session_state.pro_unlocked:
        ranked = pd.DataFrame(what_if_photo(models, result["flags"]))
        if ranked.empty:
            st.write("Nothing to fix - all photo flags are already in their best state.")
        else:
            st.dataframe(ranked[["fix", "predicted_gain", "tip"]], hide_index=True, width="stretch",
                         alt="Ranked list of photo fixes with predicted pawpularity gain for the scored pet")
            st.caption("Gains are small and a few can be negative (e.g. Eyes): flags are correlated in the real data "
                       "(blurry photos always have Eyes=0), so single-flag effects are associations, not causes. "
                       "Notebook section 4 shows the full picture.")
    else:
        st.write("Unlock the full ranking (simulated checkout - no real charge), or use the free shelter code below.")
        code = st.text_input("Shelter / rescuer code (demo hint: SHELTER2027)", key="pro_code")
        c_buy, c_code = st.columns(2)
        if c_buy.button("Buy Pro - RM12 simulated checkout", icon=":material/lock_open:", width="stretch"):
            st.session_state.pro_unlocked = True
            st.rerun()
        if c_code.button("Apply code", icon=":material/redeem:", width="stretch"):
            if code.strip().upper() == "SHELTER2027":
                st.session_state.pro_unlocked = True
                st.rerun()
            else:
                st.error("That code was not recognised. Demo hint: SHELTER2027.", title="Invalid code")
