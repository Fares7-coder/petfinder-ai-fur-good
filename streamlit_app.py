"""FurGood Booster - entry point. PetFinder.my AI Fur Good hackathon demo.

A digital fundraising system: ML scores a pet profile's photo (Pawpularity)
and adoption speed, suggests concrete fixes, and connects donors, sponsors
and everyday community actions to funding for that pet's care.
All payments are simulated sandbox checkout - no real charges.
"""
import streamlit as st

st.set_page_config(page_title="FurGood Booster", page_icon=":material/pets:", layout="wide")

# One clear place for cross-page session state.
st.session_state.setdefault("donations", [])          # list[dict]
st.session_state.setdefault("points", 0)
st.session_state.setdefault("points_claimed", [])      # action ids already paid
st.session_state.setdefault("booster_results", [])     # list[dict]
st.session_state.setdefault("pro_unlocked", False)
st.session_state.setdefault("selected_pet", "Mika")

page = st.navigation(
    [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:",
                help="What FurGood Booster does, how money reaches shelters, and the validation headlines."),
        st.Page("app_pages/booster.py", title="Boost my pet", icon=":material/photo_camera:",
                help="Score a pet profile photo and listing with ML, get fix suggestions, and unlock the Pro ranking."),
        st.Page("app_pages/sponsor.py", title="Sponsor a pet", icon=":material/volunteer_activism:",
                help="Fund a named pet's care through simulated sandbox checkout and track the goal."),
        st.Page("app_pages/community.py", title="Community actions", icon=":material/groups:",
                help="Earn points for verified everyday actions that unlock sponsor matching, with bot filtering."),
        st.Page("app_pages/dashboard.py", title="Dashboard and costs", icon=":material/dashboard:",
                help="Session totals plus the per-1,000-user cost versus funds-raised model."),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
