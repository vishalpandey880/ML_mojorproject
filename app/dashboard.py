"""Interactive Streamlit Dashboard for Flight Fare Prediction & Buy Now / Wait Advisory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import AIRLINES, DEPARTURE_SLOTS, FESTIVAL_PERIODS, ROUTES, SEASONS
from src.recommender import recommend_buy_or_wait

st.set_page_config(
    page_title="Flight Fare Predictor | Case Study 7",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

qp = st.query_params
plotly_template = "plotly_white"

theme_css = """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-right: 1px solid #E2E8F0 !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    color: #0F172A !important;
}
.buy-banner {
    background: #FFFFFF;
    border: 1px solid #FECACA;
    border-left: 6px solid #DC2626;
    padding: 14px 18px;
    border-radius: 8px;
    margin-bottom: 12px;
    color: #0F172A;
}
.wait-banner {
    background: #FFFFFF;
    border: 1px solid #A7F3D0;
    border-left: 6px solid #059669;
    padding: 14px 18px;
    border-radius: 8px;
    margin-bottom: 12px;
    color: #0F172A;
}
</style>
"""

st.markdown(theme_css, unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    models_dir = PROJECT_ROOT / "models"
    best_model = joblib.load(models_dir / "best_fare_model.joblib")
    low_model = joblib.load(models_dir / "quantile_low_model.joblib")
    high_model = joblib.load(models_dir / "quantile_high_model.joblib")
    with open(models_dir / "model_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    clean_df = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "flight_fares_clean.csv",
        keep_default_na=False,
        na_values=["", "NA", "NaN", "null"],
    )
    return best_model, low_model, high_model, metrics, clean_df


best_model, low_model, high_model, metrics, clean_df = load_artifacts()

# Header
st.title("✈️ Flight Fare Predictor & Buy/Wait Advisor")
st.caption(
    "Case Study 7: Regression for a Travel Booking Site  |  "
    "Developed by **Vishal Pandey** (Roll No: **150096725178**)"
)

# Sidebar Inputs
st.sidebar.header("Flight Search Parameters")

default_days = int(qp.get("days_left", 45))
default_fest = qp.get("festival", "None")
fest_keys = list(FESTIVAL_PERIODS.keys())
default_fest_idx = fest_keys.index(default_fest) if default_fest in fest_keys else 0

route_options = list(ROUTES.keys())
selected_route = st.sidebar.selectbox(
    "Route (Origin - Destination)",
    route_options,
    format_func=lambda r: f"{r} ({ROUTES[r]['popularity']}, {ROUTES[r]['dist_km']} km)",
    index=0,
)
selected_airline = st.sidebar.selectbox("Airline", list(AIRLINES.keys()), index=0)
days_left = st.sidebar.slider("Days Left Before Departure", min_value=1, max_value=60, value=default_days)
selected_season = st.sidebar.selectbox("Season", list(SEASONS.keys()), index=0)
selected_festival = st.sidebar.selectbox(
    "Festival Period",
    fest_keys,
    format_func=lambda f: f.replace("_", " "),
    index=default_fest_idx,
)
demand_index = st.sidebar.slider("Demand Index (0.15 = Low, 1.00 = Peak)", 0.15, 1.00, 0.62, 0.01)

col_sb1, col_sb2 = st.sidebar.columns(2)
with col_sb1:
    stops = st.selectbox("Stops", ["Non-stop", "1-stop"], index=0)
    is_weekend = st.checkbox("Weekend Flight", value=False)
with col_sb2:
    cabin_class = st.selectbox("Cabin Class", ["Economy", "Premium_Economy"], index=0)
    departure_slot = st.selectbox("Departure Slot", list(DEPARTURE_SLOTS.keys()), index=1)

snapshot_hour = st.sidebar.slider("Booking Check Hour (0-23)", 0, 23, 10)

query_params = {
    "airline": selected_airline,
    "route": selected_route,
    "route_popularity": ROUTES[selected_route]["popularity"],
    "distance_km": ROUTES[selected_route]["dist_km"],
    "days_left": days_left,
    "season": selected_season,
    "festival_period": selected_festival,
    "demand_index": demand_index,
    "is_weekend": int(is_weekend),
    "departure_slot": departure_slot,
    "stops": stops,
    "cabin_class": cabin_class,
    "booking_snapshot_hour": snapshot_hour,
}

rec = recommend_buy_or_wait(query_params, best_model, low_model, high_model)

tab_labels = [
    "🎯 Fare Predictor & Buy/Wait",
    "📊 Model Evaluation & Route Errors",
    "🎉 Festival Spikes & Data Audit",
]
qp_tab = qp.get("tab", "0")
default_tab_idx = int(qp_tab) if qp_tab in {"0", "1", "2"} else 0
active_tab = st.radio(
    "Navigation",
    tab_labels,
    index=default_tab_idx,
    horizontal=True,
    label_visibility="collapsed",
)

# ==============================================================================
# TAB 1: Fare Predictor & Buy Now / Wait
# ==============================================================================
if active_tab == tab_labels[0]:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predicted Fare Today", f"₹{rec.current_fare:,.0f}")
    k2.metric(
        "80% Prediction Range",
        f"₹{rec.current_low:,.0f}–₹{rec.current_high:,.0f}",
        delta=f"Spread: {rec.uncertainty_pct:.1f}%",
        delta_color="off",
    )
    k3.metric(
        "Recommendation",
        rec.decision,
        delta=f"Confidence: {rec.confidence_label}",
        delta_color="normal" if rec.decision == "WAIT" else "inverse",
    )
    k4.metric(
        "Best Projected Window",
        f"{rec.best_future_day} days left",
        delta=f"Est. savings: INR {max(0.0, rec.expected_savings):,.0f}",
    )

    banner_cls = "wait-banner" if rec.decision == "WAIT" else "buy-banner"
    icon = "⏳" if rec.decision == "WAIT" else "🔥"
    note_color = "#334155"
    st.markdown(
        f"""
        <div class="{banner_cls}">
            <strong>{icon} Advisory: {rec.decision}</strong> — {rec.reason}<br/>
            <span style="font-size: 0.90rem; color: {note_color};">
                <strong>Uncertainty Disclosure:</strong> {rec.uncertainty_note}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive Plotly Fare Trend Graph
    traj = rec.trajectory.sort_values("days_left", ascending=False)
    fig = go.Figure()

    # Uncertainty band
    fig.add_trace(
        go.Scatter(
            x=list(traj["days_left"]) + list(traj["days_left"][::-1]),
            y=list(traj["upper_p90"]) + list(traj["lower_p10"][::-1]),
            fill="toself",
            fillcolor="rgba(14, 165, 233, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="80% Prediction Interval (P10-P90)",
        )
    )

    # Point prediction line
    fig.add_trace(
        go.Scatter(
            x=traj["days_left"],
            y=traj["predicted_fare"],
            mode="lines+markers",
            line=dict(color="#1E3A8A", width=3),
            marker=dict(size=5),
            name="Predicted Fare (INR)",
        )
    )

    # Current day marker
    fig.add_trace(
        go.Scatter(
            x=[days_left],
            y=[rec.current_fare],
            mode="markers+text",
            marker=dict(size=13, color="#DC2626" if rec.decision == "BUY NOW" else "#F59E0B", symbol="diamond"),
            text=[f"Today ({days_left}d): INR {rec.current_fare:,.0f}"],
            textposition="top right",
            name="Current Search Day",
        )
    )

    # Optimal future day marker
    if days_left > 1:
        fig.add_trace(
            go.Scatter(
                x=[rec.best_future_day],
                y=[rec.min_future_fare],
                mode="markers+text",
                marker=dict(size=12, color="#059669", symbol="star"),
                text=[f"Projected Low ({rec.best_future_day}d): INR {rec.min_future_fare:,.0f}"],
                textposition="bottom left",
                name="Projected Optimal Window",
            )
        )

    # Highlight Buy Now surge zone (< 7 days)
    fig.add_vrect(
        x0=min(7, days_left),
        x1=1,
        fillcolor="rgba(220, 38, 38, 0.08)",
        layer="below",
        line_width=0,
        annotation_text="BUY NOW Surge Zone (<=7d)",
        annotation_position="top left",
    )

    fig.update_layout(
        template=plotly_template,
        title=f"Projected Fare Trend vs. Days Left ({selected_route} | {selected_airline} | {selected_season})",
        xaxis_title="Days Left Before Departure (Approaching Departure ->)",
        yaxis_title="Predicted Fare (INR)",
        xaxis=dict(autorange="reversed"),
        hovermode="x unified",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)

    with st.expander("View Day-by-Day Fare Trajectory Table"):
        st.dataframe(traj.reset_index(drop=True), use_container_width=True)

    with st.expander("How Uncertainty Is Communicated to Users (Design Principles)"):
        st.markdown(
            """
            - **80% Prediction Interval (P10–P90 Band):** Quantile regression models (`quantile_low_model`, `quantile_high_model`) show a realistic price range instead of a single overconfident number.
            - **Relative Spread (%):** Summarizes interval width relative to today's predicted fare so users can see at a glance how volatile the route is.
            - **Confidence Tier (`High` / `Moderate` / `Low`):** Automatically downgrades to `Low` during festival periods, on `Less-Popular` routes with sparser history, or when spread exceeds 32%.
            - **Honest Non-Guarantee Disclosure:** Explicitly states that forecasts are probabilistic estimates and that airlines re-price seats dynamically based on live inventory.
            """
        )

# ==============================================================================
# TAB 2: Model Evaluation & Busy vs Less-Popular Route Errors
# ==============================================================================
elif active_tab == tab_labels[1]:
    st.subheader("1. Regression Model Comparison (Test Set)")
    rows = []
    for m_name, m_data in metrics["models"].items():
        ov = m_data["overall"]
        rows.append(
            {
                "Model": m_name,
                "MAE (INR)": ov["mae"],
                "RMSE (INR)": ov["rmse"],
                "R-Squared": ov["r2"],
                "MAPE (%)": ov["mape_pct"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("RMSE (INR)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.info(
        f"**Why a Straight Line Underfits:** Linear Regression achieves R² = "
        f"{metrics['models']['Linear Regression']['overall']['r2']:.4f} "
        f"(RMSE = INR {metrics['models']['Linear Regression']['overall']['rmse']:,.0f}), "
        f"whereas **{metrics['best_model']}** achieves R² = "
        f"{metrics['models'][metrics['best_model']]['overall']['r2']:.4f} "
        f"(RMSE = INR {metrics['models'][metrics['best_model']]['overall']['rmse']:,.0f}). "
        "A straight line cannot capture the sharp exponential fare surge in the final 7-10 days "
        "or non-linear festival/demand interactions."
    )

    with st.expander("Conceptual Model: Regression & Capturing Non-Linear Departure Surges"):
        st.markdown(
            """
            - **Regression for Fare Estimation:** Predicts a continuous ticket price (`fare_inr`) from route, airline, timing, cabin, and demand features rather than a discrete category.
            - **Capturing the Sharp Rise Near Departure:** Fares stay relatively flat 30–60 days out and then climb steeply inside the final 7–10 days. Conceptually, this non-linear curve is captured through:
              1. **Domain-engineered urgency features** — `exp_urgency = exp(-days_left / 5)` and `is_last_week` (`days_left <= 7`) encode accelerating last-minute pressure.
              2. **Tree-based ensemble splits** — Gradient Boosting partitions `days_left`, `demand_index`, `festival_period`, and `route_popularity` into piecewise regions, modeling sharp inflection points and feature interactions that a single global straight line misses.
            """
        )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.subheader("2. Busy vs. Less-Popular Route Errors")
        pop_rows = []
        best_pop = metrics["models"][metrics["best_model"]]["by_route_popularity"]
        for pop_tier in ["Busy", "Moderate", "Less-Popular"]:
            d = best_pop[pop_tier]
            pop_rows.append(
                {
                    "Route Tier": pop_tier,
                    "Test Samples": d["count"],
                    "MAE (INR)": d["mae"],
                    "RMSE (INR)": d["rmse"],
                    "R-Squared": d["r2"],
                }
            )
        pop_df = pd.DataFrame(pop_rows)
        st.dataframe(pop_df, use_container_width=True, hide_index=True)
        fig_pop = px.bar(
            pop_df,
            x="Route Tier",
            y=["MAE (INR)", "RMSE (INR)"],
            barmode="group",
            template=plotly_template,
            title=f"Error Comparison by Route Popularity ({metrics['best_model']})",
        )
        st.plotly_chart(fig_pop, use_container_width=True, theme=None)

    with col_m2:
        st.subheader("3. Buy Now / Wait Decision Evaluation")
        rec_eval = metrics["recommendation_evaluation"]
        c_a, c_b = st.columns(2)
        c_a.metric("Decision Accuracy", f"{rec_eval['decision_accuracy_pct']}%")
        c_b.metric("Avg Regret vs Oracle", f"INR {rec_eval['avg_regret_inr']:,.0f}")
        st.metric(
            "Avg Savings vs Immediate Buy",
            f"INR {rec_eval['avg_savings_vs_immediate_buy_inr']:,.0f}",
        )
        st.metric(
            "Empirical 80% Interval Coverage",
            f"{metrics['uncertainty_interval_coverage_pct']}%",
        )
        st.caption(
            f"Evaluated on {rec_eval['scenarios_evaluated']} held-out flight scenarios with >= 10 days left."
        )

        # Feature importances
        feat_df = pd.DataFrame(metrics["top_features"][:10])
        fig_feat = px.bar(
            feat_df,
            x="importance",
            y="feature",
            orientation="h",
            template=plotly_template,
            title="Top 10 Predictive Features (Gradient Boosting)",
        )
        fig_feat.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_feat, use_container_width=True, theme=None)

# ==============================================================================
# TAB 3: Festival Spikes & Data Audit
# ==============================================================================
elif active_tab == tab_labels[2]:
    st.subheader("Why Past Fares May Not Predict Festival-Season Fares")
    st.write(
        "Festival periods (Diwali, Durga Puja, Christmas/New Year, Holi, Eid) introduce "
        "non-stationary demand shocks, abrupt seat sell-outs, and higher price dispersion. "
        "Models trained primarily on off-peak historical fares under-predict festival surges "
        "and exhibit wider residual errors during festivals."
    )

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        econ_df = clean_df[clean_df["cabin_class"] == "Economy"]
        fig_fest = px.box(
            econ_df,
            x="festival_period",
            y="fare_inr",
            color="festival_period",
            template=plotly_template,
            title="Economy Fare Distribution: Normal vs. Festival Periods",
        )
        fig_fest.update_layout(showlegend=False)
        st.plotly_chart(fig_fest, use_container_width=True, theme=None)

    with col_f2:
        fest_comp = metrics["models"][metrics["best_model"]]["by_festival"]
        fc_df = pd.DataFrame(
            [
                {"Period": "Normal", "MAE (INR)": fest_comp["Normal"]["mae"], "RMSE (INR)": fest_comp["Normal"]["rmse"]},
                {"Period": "Festival", "MAE (INR)": fest_comp["Festival"]["mae"], "RMSE (INR)": fest_comp["Festival"]["rmse"]},
            ]
        )
        fig_fc = px.bar(
            fc_df,
            x="Period",
            y=["MAE (INR)", "RMSE (INR)"],
            barmode="group",
            template=plotly_template,
            title="Prediction Error: Normal vs. Festival Periods",
        )
        st.plotly_chart(fig_fc, use_container_width=True, theme=None)

    st.subheader("Data Preprocessing & Cleaning Audit")
    prep = metrics["preprocessing"]
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Raw Rows", f"{prep['initial_rows']:,}")
    p2.metric("Duplicates Removed", f"{prep['duplicates_removed']:,}")
    p3.metric("Outliers Removed", f"{prep['outliers_removed']:,}")
    p4.metric("Missing Fixed", f"{prep['missing_values_before']:,} -> {prep['missing_values_after']}")
    p5.metric("Clean Rows", f"{prep['final_rows']:,}")

    st.subheader("Feature Definitions & How Festival Spikes Are Treated")
    feature_defs = pd.DataFrame(
        [
            {"Feature": "days_left", "Type": "Numeric (1–60)", "Definition": "Days remaining between booking check and departure date."},
            {"Feature": "route_popularity", "Type": "Categorical", "Definition": "Traffic tier of the city pair: Busy, Moderate, or Less-Popular."},
            {"Feature": "season", "Type": "Categorical", "Definition": "Travel season (e.g., Peak_Summer, Winter_Holiday, Monsoon, Regular)."},
            {"Feature": "airline", "Type": "Categorical", "Definition": "Operating carrier (IndiGo, Air India, Vistara, SpiceJet, Akasa Air)."},
            {"Feature": "festival_period", "Type": "Categorical", "Definition": "Holiday window (None, Diwali, Durga_Puja, Christmas_NewYear, Holi, Eid)."},
            {"Feature": "demand_index", "Type": "Numeric (0.15–1.00)", "Definition": "Normalized route demand proxy; higher values reflect fuller cabins."},
            {"Feature": "exp_urgency / is_last_week", "Type": "Engineered", "Definition": "exp(-days_left / 5) and <=7-day flag to model late-booking fare surges."},
            {"Feature": "is_festival", "Type": "Engineered (0/1)", "Definition": "Binary indicator separating festival windows from normal travel periods."},
        ]
    )
    st.dataframe(feature_defs, use_container_width=True, hide_index=True)
    st.markdown(
        "**How Festival Spikes Are Treated:** Festival periods are explicitly isolated using `festival_period` "
        "and `is_festival` so the regression model learns festival-specific price shifts without distorting off-peak baselines. "
        "In the advisory layer, any festival search within `21` days of departure triggers a conservative **BUY NOW** recommendation "
        "and sets confidence to **Low** with a wider uncertainty disclosure."
    )
