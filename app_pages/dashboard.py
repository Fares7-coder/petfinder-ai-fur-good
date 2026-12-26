import pandas as pd
import streamlit as st

from furgood.ui import load_models_cached

st.caption("Your demo-session totals, plus the unit-economics model judges asked for: "
           "cost per 1,000 active users versus expected funds raised.")
models = load_models_cached()
metrics = models.get("metrics", {})

st.subheader("This demo session")
donations = st.session_state.donations
d1, d2, d3, d4 = st.columns(4)
d1.metric("Simulated donations", len(donations))
d2.metric("Total donated (simulated)", f"RM{sum(d['amount'] for d in donations):,.0f}")
d3.metric("Fur Points earned", st.session_state.points)
d4.metric("Profiles scored", len(st.session_state.booster_results))
if donations:
    df = pd.DataFrame(donations)
    st.dataframe(df, hide_index=True, width="stretch",
                 alt="Table of simulated donations made in this demo session")
    st.download_button("Download session donations (CSV)", df.to_csv(index=False), "furgood_donations.csv",
                       icon=":material/download:", width="content")
else:
    st.write("No donations yet - try Sponsor a pet. Fur Points from verified actions appear on Community actions.")

st.subheader("Unit economics per 1,000 active users / month (adjust the assumptions)")
u1, u2, u3 = st.columns(3)
hosting = u1.number_input("Hosting (US$/month, whole deployment)", min_value=0.0, max_value=500.0, value=0.0,
                          help="0 = Streamlit Community Cloud free tier. Enter a VPS/container price to stress-test.")
inference = u2.number_input("Inference + bandwidth (US$ per 1,000 predictions)", min_value=0.0, max_value=10.0, value=0.02, step=0.01,
                            help="Classical ML on CPU: a prediction is a few ms of CPU, no LLM/API calls. "
                                 "This is deliberately pessimistic; see docs/COST_MODEL.md.")
predictions_per_user = u3.number_input("Predictions per active user / month", min_value=0.0, max_value=100.0, value=6.0)

v1, v2, v3 = st.columns(3)
donor_rate = v1.slider("Share of users who donate in a month (%)", 0.0, 30.0, 8.0)
avg_donation = v2.number_input("Average donation (RM)", min_value=1.0, value=30.0)
pro_rate = v3.slider("Share of rescuers buying Pro (%)", 0.0, 30.0, 3.0)

users = 1000
preds = users * predictions_per_user
cost_inf = inference * preds / 1000.0
cost_total = hosting + cost_inf
donations_rm = users * donor_rate / 100.0 * avg_donation
pro_rm = users * pro_rate / 100.0 * 12.0  # RM12 Pro price
funds_rm = donations_rm + pro_rm
usd_rate = 4.2  # illustrative RM per US$
cost_usd_per_1000 = cost_total
funds_usd_per_1000 = funds_rm / usd_rate

c1, c2, c3 = st.columns(3)
c1.metric("Cost per 1,000 users (US$)", f"${cost_usd_per_1000:,.2f}")
c2.metric("Expected funds per 1,000 users (US$ equiv.)", f"${funds_usd_per_1000:,.2f}",
          help=f"Donations RM{donations_rm:,.0f} + Pro RM{pro_rm:,.0f} at RM{usd_rate}/US$")
c3.metric("Gross margin per 1,000 users", f"${funds_usd_per_1000 - cost_usd_per_1000:,.2f}",
          delta="Positive even under pessimistic hosting" if funds_usd_per_1000 > cost_usd_per_1000 else "Negative - adjust assumptions")
chart_df = pd.DataFrame({"item": ["Funds raised", "Hosting + inference cost"],
                         "US$ per 1,000 users": [funds_usd_per_1000, cost_usd_per_1000]})
st.bar_chart(chart_df.set_index("item"), alt="Expected funds raised versus running cost per 1,000 active users, in US dollars")
st.caption("Why so cheap: four small classical models cached in memory, no paid APIs, no LLM calls, "
           "static-friendly pages, and free-tier hosting. Even at the pessimistic inference price above, "
           "cost is a rounding error next to a single average donation. Full workings: docs/COST_MODEL.md.")

if metrics:
    st.subheader("Model validation summary (same numbers as the Kaggle notebook)")
    rows = []
    paw_m = metrics.get("pawpularity", {})
    ado_m = metrics.get("adoption", {})
    bot_m = metrics.get("bot_filter", {})
    rows.append({"Model": "Pawpularity (photo flags → 0-100)", "Metric": "R² (5-fold CV)",
                 "Value": paw_m.get(f"{paw_m.get('selected_model', 'hgb')}_cv", {}).get("r2"),
                 "Baseline": paw_m.get("mean_baseline", {}).get("r2"),
                 "Selected": paw_m.get("selected_model")})
    rows.append({"Model": "Adoption speed (profile → 0-4)", "Metric": "R² (5-fold CV)",
                 "Value": ado_m.get("speed_hgb_cv", {}).get("r2") if ado_m.get("speed_selected_model") == "hgb" else ado_m.get("speed_ridge_cv", {}).get("r2"),
                 "Baseline": ado_m.get("speed_mean_baseline", {}).get("r2"),
                 "Selected": ado_m.get("speed_selected_model")})
    rows.append({"Model": "Adopted ≤30 days (profile → probability)", "Metric": "ROC-AUC (5-fold CV)",
                 "Value": ado_m.get("fast_logit_auc_cv") if ado_m.get("fast_selected_model") == "logit" else ado_m.get("fast_auc_cv"),
                 "Baseline": 0.5, "Selected": ado_m.get("fast_selected_model")})
    rows.append({"Model": "Bot filter (session → probability)", "Metric": "ROC-AUC (holdout)",
                 "Value": bot_m.get("auc_holdout"), "Baseline": 0.5, "Selected": "hgb"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 alt="Validation summary table comparing each FurGood model's score against its baseline")
    st.caption(f"Pawpularity data: {metrics.get('data_sources', {}).get('pawpularity')} · "
               f"Adoption data: {metrics.get('data_sources', {}).get('adoption')} · "
               "Bot logs are always synthetic (no real clickstream in the starter data).")
