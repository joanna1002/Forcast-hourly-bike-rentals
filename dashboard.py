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
st.sidebar.header("Operating assumptions")

available_bikes = st.sidebar.number_input(
    "Available bikes",
    min_value=0,
    max_value=10000,
    value=1000,
    step=50,
    help="Total available bikes for deployment",
)

rentals_per_bike_hr = st.sidebar.number_input(
    "Rentals per bike-hour (u)",
    min_value=0.1,
    max_value=10.0,
    value=1.5,
    step=0.1,
    format="%.1f",
    help="Expected rentals served per bike per hour",
)

st.sidebar.divider()
st.sidebar.header("Enter the date and weather forecast")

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
    st.sidebar.caption("Edit hourly weather overrides (0–23h):")
    hourly_weather_df = st.sidebar.data_editor(
        hourly_weather_df,
        hide_index=True,
        use_container_width=True,
        height=300,
        column_config={
            "Hour": st.column_config.NumberColumn("Hr", disabled=True, format="%d"),
            "Conditions": st.column_config.SelectboxColumn(
                "Cond.", options=list(weather_options.values()), required=True
            ),
            "Temp °C": st.column_config.NumberColumn("°C", min_value=-8.0, max_value=39.0, step=1.0),
            "Humidity %": st.column_config.NumberColumn("Hum%", min_value=0, max_value=100, step=5),
            "Wind km/h": st.column_config.NumberColumn("Wind", min_value=0.0, max_value=67.0, step=1.0),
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
hist_bikes = np.ceil(hist_total / rentals_per_bike_hr).astype(int)
ml_bikes = np.ceil(pred_total / rentals_per_bike_hr).astype(int)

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
st.subheader("1. Forecast hourly rentals")

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "ML forecast, hr (avg)",
    f"{ml_hr_avg:,.1f}",
    delta=f"{pct_vs_hist:+.0f}% vs hist.",
)
m2.metric(
    "Historical avg, hr (avg)",
    f"{hist_hr_avg:,.1f}",
)
m3.metric(
    "Peak hour (ML)",
    peak_hr_label,
    delta=f"{peak_hr_rentals:,.0f} rentals",
    delta_color="off",
)
m4.metric(
    "Casual / registered",
    f"{casual_share:.0f}% / {reg_share:.0f}%",
)

rider_view = st.radio(
    "Forecast breakdown series",
    options=["Total", "Casual", "Registered"],
    horizontal=True,
    label_visibility="collapsed",
)

if rider_view == "Total":
    y_ml_series, y_hist_series = pred_total, hist_total
elif rider_view == "Casual":
    y_ml_series, y_hist_series = pred_casual, hist_casual
else:
    y_ml_series, y_hist_series = pred_registered, hist_registered

fig_rentals = go.Figure()
fig_rentals.add_trace(
    go.Scatter(
        x=hours,
        y=y_ml_series,
        mode="lines",
        name="ML forecast",
        line=dict(color="#1f77b4", width=2.5),
    )
)
fig_rentals.add_trace(
    go.Scatter(
        x=hours,
        y=y_hist_series,
        mode="lines",
        name="Historical average",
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
st.subheader("2. Recommended bikes in service")

b1, b2, b3 = st.columns(3)
b1.metric(
    "Peak bikes needed (ML)",
    f"{peak_bikes_needed:,}",
)
b2.metric(
    "Additional bikes needed (day)",
    f"{additional_bikes_needed:+,}",
    delta=f"{bike_hours_diff:+,} bike-hrs vs hist.",
    delta_color="off",
)
b3.metric(
    "Hours exceeding available bikes",
    f"{hours_limited_by_bikes}",
    delta="available bikes sufficient" if hours_limited_by_bikes == 0 else f"exceeds {available_bikes:,} available bikes",
    delta_color="normal" if hours_limited_by_bikes == 0 else "inverse",
)

fig_bikes = go.Figure()
fig_bikes.add_trace(
    go.Scatter(
        x=hours,
        y=hist_bikes,
        mode="lines",
        name="Historical average",
        line=dict(color="#d97724", width=2),
    )
)
fig_bikes.add_trace(
    go.Scatter(
        x=hours,
        y=ml_bikes,
        mode="lines",
        name="ML forecast",
        line=dict(color="#1f77b4", width=2.5),
    )
)
fig_bikes.add_hline(
    y=available_bikes,
    line_dash="dash",
    line_color="#7f7f7f",
    line_width=1.5,
    annotation_text=f"Available bikes {available_bikes:,}",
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
    f"Compared with the ML forecast, the historical-average plan has **too few bikes in {hist_too_few_hrs} hours** "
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
        "ML Casual": np.round(pred_casual, 1),
        "ML Registered": np.round(pred_registered, 1),
        "ML Total Forecast": np.round(pred_total, 1),
        "Hist Avg Forecast": np.round(hist_total, 1),
        "Hist Avg Bikes": hist_bikes,
        "ML Recommended Bikes": ml_bikes,
        "Available Bikes": available_bikes,
        "Gap vs Available Bikes": available_bikes - ml_bikes,
    }
)

col_tbl, col_dl = st.columns([4, 1])
with col_dl:
    csv_bytes = plan_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download plan (CSV)",
        data=csv_bytes,
        file_name=f"bike_deployment_plan_{selected_date.isoformat()}.csv",
        mime="text/csv",
    )

with st.expander("Hourly plan table", expanded=False):
    st.dataframe(plan_df, use_container_width=True, hide_index=True)