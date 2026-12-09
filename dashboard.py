from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Bike deployment planner",
    page_icon="🚲",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


@st.cache_resource
def load_model_artifacts():
    model_path = RESULTS_DIR / "non_atemp_selected_models.joblib"
    if model_path.is_file():
        return joblib.load(model_path)
    return None


@st.cache_data
def load_fallback_predictions():
    pred_path = RESULTS_DIR / "non_atemp_test_predictions.csv"
    if pred_path.is_file():
        return pd.read_csv(pred_path, parse_dates=["timestamp"])
    return None


def month_to_season(m: int) -> int:
    # UCI Bike Sharing mapping: 1:Spring (Mar-May), 2:Summer (Jun-Aug), 3:Fall (Sep-Nov), 4:Winter (Dec-Feb)
    if m in (3, 4, 5):
        return 1
    if m in (6, 7, 8):
        return 2
    if m in (9, 10, 11):
        return 3
    return 4


# ==========================================
# Decision analysis helpers (same logic as decision_sim.py)
# Buffer is calibrated on Sep 2012 forecast errors; plans are scored on
# Oct-Dec 2012, so the evaluation hours never set the buffer.
# ==========================================
CALIBRATION_END = pd.Timestamp("2012-10-01")
POLICIES = [
    ("Past average", "total_historical_average", False),
    ("Past average + extra bikes", "total_historical_average", True),
    ("Weather-aware forecast", "total_selected", False),
    ("Weather-aware forecast + extra bikes", "total_selected", True),
]


def buffer_for(preds, column, tau):
    cal = preds[preds["timestamp"] < CALIBRATION_END]
    return float(np.quantile(cal["cnt"] - cal[column], tau))


@st.cache_data
def simulate_policies(preds, u, tau, fleet, cost_ratio):
    evaluation = preds[preds["timestamp"] >= CALIBRATION_END]
    demand = evaluation["cnt"].to_numpy()
    rows = []
    for name, column, buffered in POLICIES:
        q = buffer_for(preds, column, tau) if buffered else 0.0
        bikes = np.minimum(fleet, np.ceil(np.maximum(evaluation[column].to_numpy() + q, 0) / u))
        lost = np.maximum(demand - u * bikes, 0)
        idle = np.maximum(bikes - demand / u, 0)
        rows.append(
            {
                "Plan": name,
                "Extra rides planned for, per hour": round(q, 1),
                "Missed rides %": round(100 * lost.sum() / demand.sum(), 1),
                "Unused bike-hours": int(idle.sum()),
                "Hours with enough bikes %": round(100 * (lost == 0).mean(), 1),
                "Bike-hours on the street": int(bikes.sum()),
                "Overall cost": int(cost_ratio * lost.sum() + idle.sum()),
            }
        )
    return pd.DataFrame(rows)


artifacts = load_model_artifacts()
fallback_preds = load_fallback_predictions()

if artifacts is None and fallback_preds is None:
    st.error(
        "Neither `results/non_atemp_selected_models.joblib` nor `results/non_atemp_test_predictions.csv` was found. "
        "Please run `python model_non_atemp.py` first."
    )
    st.stop()

# ==========================================
# Left Sidebar: Operating Assumptions & Date/Weather Forecast
# ==========================================
st.sidebar.header("Your fleet")

available_bikes = st.sidebar.number_input(
    "Available bikes",
    min_value=0,
    max_value=10000,
    value=1000,
    step=50,
    help="How many bikes you can put on the street tomorrow",
)

rentals_per_bike_hr = st.sidebar.number_input(
    "Rides each bike handles per hour",
    min_value=0.1,
    max_value=10.0,
    value=1.5,
    step=0.1,
    format="%.1f",
    help="On average, how many rides one bike can serve in an hour",
)

use_buffer = st.sidebar.checkbox(
    "Plan extra bikes for busy surprises",
    value=True,
    help="Adds extra bikes each hour, sized from how far past forecasts fell short",
)
service_target = st.sidebar.select_slider(
    "Aim for enough bikes in",
    options=[0.5, 0.7, 0.8, 0.9, 0.95, 0.99],
    value=0.9,
    format_func=lambda v: f"{v:.0%} of hours",
    help="Higher means fewer missed rides but more bikes sitting unused",
)
cost_ratio = st.sidebar.slider(
    "How costly is a missed ride?",
    min_value=1,
    max_value=10,
    value=3,
    format="%dx",
    help="Compared with one bike sitting unused for an hour. 3x means one missed ride hurts as much as three unused bike-hours.",
)

st.sidebar.divider()
st.sidebar.header("Day and weather")

selected_date = st.sidebar.date_input(
    "Date",
    value=date(2012, 10, 15),
)

is_holiday = st.sidebar.checkbox("Public holiday", value=False)

# Derive calendar attributes from selected date
day_name = selected_date.strftime("%A")
# UCI weekday convention: 0 = Sunday, 1 = Monday, ..., 6 = Saturday
uci_weekday = (selected_date.weekday() + 1) % 7
is_weekend = uci_weekday in (0, 6)
workingday = 0 if (is_weekend or is_holiday) else 1
day_status_label = "working day" if workingday == 1 else ("public holiday" if is_holiday else "weekend")

st.sidebar.caption(f"**{day_name}** · {day_status_label}")

weather_options = {
    1: "Clear",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Snow",
}
weather_label_to_code = {v: k for k, v in weather_options.items()}

default_condition_label = st.sidebar.selectbox(
    "Conditions",
    options=list(weather_options.values()),
    index=0,
)
default_temp_c = st.sidebar.number_input(
    "Temp °C",
    min_value=-8.0,
    max_value=39.0,
    value=20.0,
    step=1.0,
    format="%.0f",
)
default_hum_pct = st.sidebar.number_input(
    "Humidity %",
    min_value=0,
    max_value=100,
    value=60,
    step=5,
)
default_wind_kmh = st.sidebar.number_input(
    "Wind km/h",
    min_value=0.0,
    max_value=67.0,
    value=12.0,
    step=1.0,
    format="%.0f",
)

adjust_hourly = st.sidebar.checkbox("Adjust weather hour by hour", value=False)

hourly_weather_df = pd.DataFrame(
    {
        "Hour": list(range(24)),
        "Conditions": [default_condition_label] * 24,
        "Temp °C": [float(default_temp_c)] * 24,
        "Humidity %": [int(default_hum_pct)] * 24,
        "Wind km/h": [float(default_wind_kmh)] * 24,
    }
)

if adjust_hourly:
    st.sidebar.caption("Change the weather for specific hours:")
    hourly_weather_df = st.sidebar.data_editor(
        hourly_weather_df,
        hide_index=True,
        use_container_width=True,
        height=300,
        column_config={
            "Hour": st.column_config.NumberColumn("Hour", disabled=True, format="%d"),
            "Conditions": st.column_config.SelectboxColumn(
                "Weather", options=list(weather_options.values()), required=True
            ),
            "Temp °C": st.column_config.NumberColumn("Temp °C", min_value=-8.0, max_value=39.0, step=1.0),
            "Humidity %": st.column_config.NumberColumn("Humidity %", min_value=0, max_value=100, step=5),
            "Wind km/h": st.column_config.NumberColumn("Wind km/h", min_value=0.0, max_value=67.0, step=1.0),
        },
    )

# ==========================================
# Build 24-Hour Feature Matrix & Predict
# ==========================================
hours = np.arange(24)
yr_val = 0 if selected_date.year <= 2011 else 1
mnth_val = selected_date.month
season_val = month_to_season(mnth_val)

if artifacts is not None:
    weathersit_arr = hourly_weather_df["Conditions"].map(weather_label_to_code).to_numpy()
    temp_norm_arr = (hourly_weather_df["Temp °C"].to_numpy() - (-8.0)) / (39.0 - (-8.0))
    hum_norm_arr = hourly_weather_df["Humidity %"].to_numpy() / 100.0
    wind_norm_arr = hourly_weather_df["Wind km/h"].to_numpy() / 67.0

    X_day = pd.DataFrame(
        {
            "yr": yr_val,
            "temp": temp_norm_arr,
            "hum": hum_norm_arr,
            "windspeed": wind_norm_arr,
            "hr": hours,
            "weekday": uci_weekday,
            "workingday": workingday,
            "holiday": int(is_holiday),
            "season": season_val,
            "mnth": mnth_val,
            "weathersit": weathersit_arr,
            "hr_day": hours + 24 * workingday,
        }
    )[artifacts["features"]]

    raw_casual = artifacts["casual_model"].predict(X_day)
    if artifacts["casual_model_name"] == "log_target_boosting":
        pred_casual = np.clip(np.expm1(raw_casual), 0, None)
    else:
        pred_casual = np.clip(raw_casual, 0, None)

    raw_reg = artifacts["registered_model"].predict(X_day)
    if artifacts["registered_model_name"] == "log_target_boosting":
        pred_registered = np.clip(np.expm1(raw_reg), 0, None)
    else:
        pred_registered = np.clip(raw_reg, 0, None)

    hist_day = (
        artifacts["hist_lookup"]
        .loc[artifacts["hist_lookup"]["workingday"] == workingday]
        .sort_values("hr")
    )
    hist_casual = hist_day["hist_casual"].to_numpy()
    hist_registered = hist_day["hist_registered"].to_numpy()
else:
    st.warning(
        "`results/non_atemp_selected_models.joblib` not found — showing historical average profile from test CSV. "
        "Run `python model_non_atemp.py` to enable live weather-sensitive predictions."
    )
    sub = fallback_preds[fallback_preds["workingday"] == workingday].groupby("hr", as_index=False).mean()
    pred_casual = sub["casual_log_target_boosting"].to_numpy()
    pred_registered = sub["registered_squared_error_boosting"].to_numpy()
    hist_casual = sub["casual_historical_average"].to_numpy()
    hist_registered = sub["registered_historical_average"].to_numpy()

pred_total = pred_casual + pred_registered
hist_total = hist_casual + hist_registered

# ==========================================
# Fleet Sizing Calculations
# ==========================================
if use_buffer and fallback_preds is not None:
    ml_buffer = buffer_for(fallback_preds, "total_selected", service_target)
    hist_buffer = buffer_for(fallback_preds, "total_historical_average", service_target)
else:
    ml_buffer = hist_buffer = 0.0

hist_bikes = np.ceil(np.maximum(hist_total + hist_buffer, 0) / rentals_per_bike_hr).astype(int)
ml_bikes = np.ceil(np.maximum(pred_total + ml_buffer, 0) / rentals_per_bike_hr).astype(int)

# Summary KPIs for Section 1 (Hourly Averages)
ml_hr_avg = float(pred_total.mean())
hist_hr_avg = float(hist_total.mean())
pct_vs_hist = ((ml_hr_avg - hist_hr_avg) / hist_hr_avg * 100.0) if hist_hr_avg > 0 else 0.0

peak_hr_idx = int(np.argmax(pred_total))
peak_hr_label = f"{peak_hr_idx:02d}:00"
peak_hr_rentals = float(pred_total[peak_hr_idx])

ml_day_total = float(pred_total.sum())
casual_share = (pred_casual.sum() / ml_day_total * 100.0) if ml_day_total > 0 else 0.0
reg_share = 100.0 - casual_share

# Summary KPIs for Section 2
peak_bikes_needed = int(ml_bikes.max())
ml_bike_hours = int(ml_bikes.sum())
hist_bike_hours = int(hist_bikes.sum())
bike_hours_diff = ml_bike_hours - hist_bike_hours
# Net additional bikes needed over the day relative to historical baseline:
# (ML bike-hours - Historical bike-hours) / rentals_per_bike_hr
additional_bikes_needed = int(
    np.sign(bike_hours_diff) * np.ceil(abs(bike_hours_diff) / rentals_per_bike_hr)
)
hours_limited_by_bikes = int((ml_bikes > available_bikes).sum())

# Comparison insight between ML plan and historical-average plan
hist_too_few_hrs = int((hist_bikes < ml_bikes).sum())
hist_too_many_hrs = int((hist_bikes > ml_bikes).sum())

# ==========================================
# Main View Layout
# ==========================================
st.title("Bike deployment planner")
st.caption(
    f"Plan a day · **{selected_date.isoformat()}** ({day_name}, {day_status_label}) · "
    f"Weather: {default_condition_label}, {default_temp_c:.0f}°C, {default_hum_pct}% humidity, {default_wind_kmh:.0f} km/h wind"
)

# ------------------------------------------
# Section 1: Forecast hourly rentals
# ------------------------------------------
st.subheader("1. Expected rides by hour")

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Expected rides per hour",
    f"{ml_hr_avg:,.1f}",
    delta=f"{pct_vs_hist:+.0f}% vs past average",
)
m2.metric(
    "Past average per hour",
    f"{hist_hr_avg:,.1f}",
)
m3.metric(
    "Busiest hour",
    peak_hr_label,
    delta=f"{peak_hr_rentals:,.0f} rides",
    delta_color="off",
)
m4.metric(
    "Casual riders / members",
    f"{casual_share:.0f}% / {reg_share:.0f}%",
)

rider_view = st.radio(
    "Show riders",
    options=["All riders", "Casual riders", "Members"],
    horizontal=True,
    label_visibility="collapsed",
)

if rider_view == "All riders":
    y_ml_series, y_hist_series = pred_total, hist_total
elif rider_view == "Casual riders":
    y_ml_series, y_hist_series = pred_casual, hist_casual
else:
    y_ml_series, y_hist_series = pred_registered, hist_registered

fig_rentals = go.Figure()
fig_rentals.add_trace(
    go.Scatter(
        x=hours,
        y=y_ml_series,
        mode="lines",
        name="Weather-aware forecast",
        line=dict(color="#1f77b4", width=2.5),
    )
)
fig_rentals.add_trace(
    go.Scatter(
        x=hours,
        y=y_hist_series,
        mode="lines",
        name="Past average",
        line=dict(color="#d97724", width=2),
    )
)
fig_rentals.update_layout(
    xaxis=dict(
        title=None,
        tickmode="array",
        tickvals=[0, 6, 12, 18, 23],
        ticktext=["0h", "6h", "12h", "18h", "23h"],
        showgrid=False,
    ),
    yaxis=dict(title=None, rangemode="tozero", gridcolor="#eeeeee"),
    hovermode="x unified",
    height=280,
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig_rentals, use_container_width=True)

st.divider()

# ------------------------------------------
# Section 2: Recommended bikes in service
# ------------------------------------------
st.subheader("2. Bikes to put on the street")
if use_buffer:
    st.caption(
        f"Bikes are sized to cover expected rides plus extra for busy surprises. "
        f"To have enough bikes in {service_target:.0%} of hours, the weather-aware plan adds room for "
        f"{ml_buffer:,.0f} extra rides per hour; the past-average plan needs room for {hist_buffer:,.0f}."
    )
else:
    st.caption("Bikes are sized to cover expected rides only, with no extra for surprises.")

b1, b2, b3 = st.columns(3)
b1.metric(
    "Most bikes needed at once",
    f"{peak_bikes_needed:,}",
)
b2.metric(
    "Bike-hours vs past-average plan",
    f"{bike_hours_diff:+,}",
    delta=f"{(bike_hours_diff / hist_bike_hours * 100) if hist_bike_hours else 0:+.0f}%",
    delta_color="off",
    help="One bike-hour is one bike on the street for one hour.",
)
b3.metric(
    "Hours short of bikes",
    f"{hours_limited_by_bikes}",
    delta="your fleet covers every hour" if hours_limited_by_bikes == 0 else f"need more than your {available_bikes:,} bikes",
    delta_color="normal" if hours_limited_by_bikes == 0 else "inverse",
)

fig_bikes = go.Figure()
fig_bikes.add_trace(
    go.Scatter(
        x=hours,
        y=hist_bikes,
        mode="lines",
        name="Past average",
        line=dict(color="#d97724", width=2),
    )
)
fig_bikes.add_trace(
    go.Scatter(
        x=hours,
        y=ml_bikes,
        mode="lines",
        name="Weather-aware forecast",
        line=dict(color="#1f77b4", width=2.5),
    )
)
fig_bikes.add_hline(
    y=available_bikes,
    line_dash="dash",
    line_color="#7f7f7f",
    line_width=1.5,
    annotation_text=f"Your fleet: {available_bikes:,} bikes",
    annotation_position="top left",
)
fig_bikes.update_layout(
    xaxis=dict(
        title=None,
        tickmode="array",
        tickvals=[0, 6, 12, 18, 23],
        ticktext=["0h", "6h", "12h", "18h", "23h"],
        showgrid=False,
    ),
    yaxis=dict(title=None, rangemode="tozero", gridcolor="#eeeeee"),
    hovermode="x unified",
    height=300,
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig_bikes, use_container_width=True)

st.info(
    f"Compared with the weather-aware plan, the past-average plan puts out **too few bikes in {hist_too_few_hrs} hours** "
    f"and **too many in {hist_too_many_hrs} hours**."
)

# ==========================================
# Hourly Plan Table & CSV Export
# ==========================================
plan_df = pd.DataFrame(
    {
        "Date": [selected_date.isoformat()] * 24,
        "Hour": [f"{h:02d}:00" for h in hours],
        "Conditions": hourly_weather_df["Conditions"],
        "Temp (°C)": hourly_weather_df["Temp °C"],
        "Expected casual rides": np.round(pred_casual, 1),
        "Expected member rides": np.round(pred_registered, 1),
        "Expected rides": np.round(pred_total, 1),
        "Past average rides": np.round(hist_total, 1),
        "Bikes (past-average plan)": hist_bikes,
        "Recommended bikes": ml_bikes,
        "Your fleet": available_bikes,
        "Spare bikes (negative = short)": available_bikes - ml_bikes,
    }
)

col_tbl, col_dl = st.columns([4, 1])
with col_dl:
    csv_bytes = plan_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download plan (spreadsheet)",
        data=csv_bytes,
        file_name=f"bike_deployment_plan_{selected_date.isoformat()}.csv",
        mime="text/csv",
    )

with st.expander("Hour-by-hour plan", expanded=False):
    st.dataframe(plan_df, use_container_width=True, hide_index=True)
st.divider()

# ------------------------------------------
# Section 3: Decision check on held-out days
# ------------------------------------------
st.subheader("3. How each plan would have done on past days")

if fallback_preds is None:
    st.warning("Run `python model_non_atemp.py` to enable the held-out decision comparison.")
else:
    st.caption(
        "We replayed October to December 2012 (90 days the forecast never saw) with your settings. "
        "Missed rides: people who wanted a bike when none was free. Unused bike-hours: bikes out with no one riding them. "
        "Overall cost adds up missed rides (weighted by how costly you said they are) and unused bike-hours. "
        "These are estimates from past data, not results from a real rollout."
    )
    results = simulate_policies(
        fallback_preds, rentals_per_bike_hr, service_target, available_bikes, cost_ratio
    )
    best = results.loc[results["Overall cost"].idxmin(), "Plan"]
    ml_buf = results.set_index("Plan").loc["Weather-aware forecast + extra bikes"]
    hist_buf = results.set_index("Plan").loc["Past average + extra bikes"]

    st.markdown(
        """
        <style>
        div[data-testid="stElementContainer"]:has(> div[data-testid="stMarkdown"] style) {
            display: none;
        }
        .st-key-best-plan-metric [data-testid="stMetricValue"],
        .st-key-best-plan-metric [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"],
        .st-key-best-plan-metric [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p,
        .st-key-best-plan-metric [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
        .st-key-best-plan-metric [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] p {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }
        .st-key-best-plan-metric [data-testid="stMetricValue"] {
            font-size: 1.5rem;
            line-height: 1.25;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    k1, k2, k3 = st.columns(3)
    with k1:
        with st.container(key="best-plan-metric"):
            st.metric("Best plan at your settings", best)
    k2.metric(
        "Hours with enough bikes (recommended plan)",
        f"{ml_buf['Hours with enough bikes %']:.0f}%",
        delta=f"{ml_buf['Hours with enough bikes %'] - hist_buf['Hours with enough bikes %']:+.0f} points vs past average + extra bikes",
        delta_color="off",
    )
    saved = 1 - ml_buf["Bike-hours on the street"] / hist_buf["Bike-hours on the street"]
    k3.metric(
        "Less bike time than past average + extra bikes",
        f"{100 * saved:.0f}%",
        delta=f"{int(hist_buf['Bike-hours on the street'] - ml_buf['Bike-hours on the street']):,} bike-hours",
        delta_color="off",
    )

    st.dataframe(
        results.style.format(
            {
                "Extra rides planned for, per hour": "{:,.0f}",
                "Missed rides %": "{:.1f}",
                "Unused bike-hours": "{:,}",
                "Hours with enough bikes %": "{:.1f}",
                "Bike-hours on the street": "{:,}",
                "Overall cost": "{:,}",
            }
        ).highlight_min(subset=["Overall cost"], color="#fde2cc"),
        use_container_width=True,
        hide_index=True,
    )

    # Sensitivity: which plan is cheapest as the cost of a lost rental changes
    ratios = list(range(1, 11))
    sens_rows = []
    for c in ratios:
        r = simulate_policies(
            fallback_preds, rentals_per_bike_hr, service_target, available_bikes, c
        )
        for _, row in r.iterrows():
            sens_rows.append({"cost_ratio": c, "Plan": row["Plan"], "Overall cost": row["Overall cost"]})
    sens = pd.DataFrame(sens_rows)

    colors = {
        "Past average": "#f2b880",
        "Past average + extra bikes": "#d97724",
        "Weather-aware forecast": "#8fb8de",
        "Weather-aware forecast + extra bikes": "#1f77b4",
    }
    dashes = {
        "Past average": "dot",
        "Past average + extra bikes": "solid",
        "Weather-aware forecast": "dot",
        "Weather-aware forecast + extra bikes": "solid",
    }
    fig_sens = go.Figure()
    for name, _, _ in POLICIES:
        part = sens[sens["Plan"] == name]
        fig_sens.add_trace(
            go.Scatter(
                x=part["cost_ratio"],
                y=part["Overall cost"],
                mode="lines+markers",
                name=name,
                line=dict(color=colors[name], dash=dashes[name], width=2.5),
            )
        )
    fig_sens.add_vline(x=cost_ratio, line_dash="dash", line_color="#7f7f7f", line_width=1)
    fig_sens.update_layout(
        title=dict(text="Overall cost as missed rides get more costly (lower is better)", font=dict(size=15)),
        xaxis=dict(title="How costly is a missed ride? (vs one unused bike-hour)", dtick=1, showgrid=False),
        yaxis=dict(title="Overall cost", rangemode="tozero", gridcolor="#eeeeee"),
        hovermode="x unified",
        height=360,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_sens, use_container_width=True)

    cheapest = sens.loc[sens.groupby("cost_ratio")["Overall cost"].idxmin()]
    switch = cheapest[cheapest["Plan"] != cheapest["Plan"].iloc[0]]
    if not switch.empty:
        st.info(
            f"**{cheapest['Plan'].iloc[0]}** is the cheapest plan when a missed ride costs "
            f"{cheapest['cost_ratio'].iloc[0]}x an unused bike-hour. From "
            f"{switch['cost_ratio'].iloc[0]}x and up, **{switch['Plan'].iloc[0]}** is cheapest."
        )
    else:
        st.info(f"**{cheapest['Plan'].iloc[0]}** is the cheapest plan however costly a missed ride is (1x to 10x).")

    with st.expander("What these numbers assume"):
        st.markdown(
            "- Past rides stand in for demand. When a station was empty, some riders were never counted.\n"
            "- The plan covers the whole city at once; it does not say which station each bike goes to.\n"
            "- Rides per bike, fleet size, the coverage goal and the cost of a missed ride are your inputs, not measured facts.\n"
            "- Extra bikes are sized from September 2012 and then tested on October to December.\n"
            "- Both plans get extra bikes the same way, so the comparison is fair.\n"
            "- These are estimates from replaying past days, not results from a real rollout."
        )