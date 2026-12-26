import streamlit as st

from furgood.predict import predict_bot_risk
from furgood.ui import load_models_cached

st.caption("Everyday actions earn Fur Points. A sponsor pool converts verified points into "
           "funding at RM0.05 per point (daily cap RM500, simulated). Bots earn nothing.")
models = load_models_cached()
metrics = models.get("metrics", {}).get("bot_filter", {})

quiz_correct = st.session_state.get("quiz_answer") == "First vaccination + vet check"

ACTIONS = [
    ("view_pet", "View a pet profile and read its story", 5, lambda: True),
    ("boost_pet", "Score a pet in Boost my pet", 15, lambda: len(st.session_state.booster_results) > 0),
    ("share_pet", "Share a pet profile (simulated share)", 10, lambda: True),
    ("quiz", "Answer today's pet-care quiz correctly", 10, lambda: quiz_correct),
    ("donate", "Make any sponsorship on Sponsor a pet", 25, lambda: len(st.session_state.donations) > 0),
]

st.subheader("Today's verified actions")
for action_id, label, pts, done in ACTIONS:
    claimed = action_id in st.session_state.points_claimed
    col_label, col_pts, col_btn = st.columns([3, 1, 1])
    col_label.write(label)
    col_pts.metric("Points", pts, label_visibility="collapsed")
    if claimed:
        col_btn.write(":material/check_circle: Claimed")
    else:
        if col_btn.button("Claim", key=f"claim_{action_id}", icon=":material/bolt:", width="stretch"):
            if not done():
                st.warning("Complete the action first, then claim. (Scoring a pet happens on Boost my pet; "
                           "donating on Sponsor a pet.)", title="Not done yet")
            else:
                st.session_state.pending_claim = (action_id, pts)
                st.rerun()

with st.container(border=True):
    st.markdown("**Today's pet-care quiz**")
    answer = st.selectbox("Before adopting, a kitten needs which first?", key="quiz_answer",
                          options=["Select an answer", "First vaccination + vet check",
                                   "A collar", "A bigger cage"])
    quiz_correct = answer == "First vaccination + vet check"
    if answer != "Select an answer":
        st.write("Correct - that is worth trying to claim above." if quiz_correct
                 else "Not quite - the vet check / first vaccination comes before accessories.")

st.subheader("Bot filter - live check on this session style")
st.write("Claims are screened by a classifier trained on synthetic engagement logs "
         "(the starter datasets contain no clickstream - disclosed in the notebook). "
         "Move the sliders to a human-like session, then claim.")
s1, s2, s3 = st.columns(3)
apm = s1.slider("Actions per minute", 0.0, 90.0, 2.0, help="Humans rarely exceed ~4/min; burst farming hits 15+.")
upm = s2.slider("Unique pets per minute", 0.0, 45.0, 1.0)
rep = s3.slider("Repeat same-action ratio", 0.0, 1.0, 0.2)
s4, s5, s6 = st.columns(3)
age_days = s4.slider("Account age (days)", 0, 1500, 180)
prof = s5.slider("Profile completeness (0-1)", 0.0, 1.0, 0.8)
don_z = s6.slider("Donation-size outlier score", -2.0, 6.0, 0.0)

session_style = {"actions_per_min": apm, "unique_pets_per_min": upm, "repeat_action_ratio": rep,
                 "account_age_days": age_days, "profile_complete_ratio": prof, "donation_zscore": don_z}
risk = predict_bot_risk(models, session_style)
risk_col, _ = st.columns(2)
risk_col.metric("Estimated bot risk", f"{risk:.0%}",
                help=f"Holdout AUC {metrics.get('auc_holdout', 'n/a')} on synthetic logs. "
                     "Threshold for blocking points: 50%.")

pending = st.session_state.get("pending_claim")
if pending:
    action_id, pts = pending
    if risk >= 0.5:
        st.error(f"Claim blocked: this session style looks automated (bot risk {risk:.0%}). "
                 "Points are only awarded to verified human activity - slow down and try human-paced actions.",
                 title="Bot filter blocked this claim")
        if st.button("Dismiss", icon=":material/close:", key="dismiss_block"):
            st.session_state.pending_claim = None
            st.rerun()
    else:
        st.session_state.points += pts
        st.session_state.points_claimed.append(action_id)
        st.session_state.pending_claim = None
        st.success(f"+{pts} Fur Points awarded (bot risk {risk:.0%} - verified human-paced).",
                   title="Points awarded")
        st.rerun()

pool_unlocked = min(st.session_state.points * 0.05, 500.0)
st.subheader("Sponsor pool")
p1, p2 = st.columns(2)
p1.metric("Your Fur Points today", st.session_state.points)
p2.metric("Sponsor pool unlocked (simulated)", f"RM{pool_unlocked:,.2f}")
st.progress(min(pool_unlocked / 500.0, 1.0), text="Daily sponsor pool cap: RM500 (simulated)")

st.caption("Abuse safeguards in production: this classifier plus per-account daily caps, PetFinder.my login, "
           "CAPTCHA on bursts, and shelter-side payout review. Low-and-slow bots that perfectly mimic humans "
           "remain a known limitation - see the notebook error analysis.")
