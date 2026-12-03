from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Hourly Bike Rental Forecast & Fleet Plan Dashboard",
    page_icon="🚲",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


@st.cache_data
def load_csv_data():
    preds = pd.read_csv(
        RESULTS_DIR / "non_atemp_test_predictions.csv", parse_dates=["timestamp"]
    )
    metrics = pd.read_csv(RESULTS_DIR / "non_atemp_train_test_metrics.csv")
    return preds, metrics


@st.cache_resource
def load_model_artifacts():
    model_path = RESULTS_DIR / "non_atemp_selected_models.joblib"
    if model_path.is_file():
        return joblib.load(model_path)
    return None


required_files = ["non_atemp_test_predictions.csv", "non_atemp_train_test_metrics.csv"]
if not all((RESULTS_DIR / f).is_file() for f in required_files):
    st.error(
        "Prediction result files not found under `results/`. Please run `python3 model_non_atemp.py` first and ensure the `results/` directory exists."
    )
    st.stop()

preds, metrics = load_csv_data()
artifacts = load_model_artifacts()

# ==========================================
# Operational Inputs Sidebar
# ==========================================
st.sidebar.header("🚲 Operational Inputs")

available_bikes = st.sidebar.number_input(
    "Available Bikes",
    min_value=0,
    max_value=5000,
    value=250,
    step=10,
    help="Total number of bikes currently available for deployment across stations/fleet",
)

rentals_per_bike_hr = st.sidebar.number_input(
    "Expected Rentals per Bike-Hour",
    min_value=0.5,
    max_value=5.0,
    value=1.5,
    step=0.1,
    format="%.1f",
    help="Average number of rentals a single bike can serve per hour",
)

buffer_pct = st.sidebar.slider(
    "Safety Buffer (%)",
    min_value=0,
    max_value=30,
    value=10,
    step=5,
    help="Extra percentage of bikes reserved to absorb peak demand fluctuations",
)

st.sidebar.divider()
st.sidebar.header("📅 Historical Test Filters")

min_date = preds["timestamp"].min().date()
max_date = preds["timestamp"].max().date()
default_end = min(min_date + pd.Timedelta(days=6), max_date)

date_range = st.sidebar.date_input(
    "Test Date Range (Post 2012-09-01)",
    value=(min_date, default_end),
    min_value=min_date,
    max_value=max_date,
)

day_filter = st.sidebar.selectbox(
    "Day Type",
    options=["All", "Working Day", "Weekend / Holiday"],
)

# Filter data
df = preds.copy()
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = date_range
    df = df[(df["timestamp"].dt.date >= start_d) & (df["timestamp"].dt.date <= end_d)]
elif isinstance(date_range, (list, tuple)) and len(date_range) == 1:
    df = df[df["timestamp"].dt.date == date_range[0]]

if day_filter == "Working Day":
    df = df[df["workingday"] == 1]
elif day_filter == "Weekend / Holiday":
    df = df[df["workingday"] == 0]

if df.empty:
    st.warning("No data available for the selected filters. Please adjust the date range or day type.")
    st.stop()

# ==========================================
# Fleet Allocation Calculation Logic
# ==========================================
buffer_factor = 1.0 + (buffer_pct / 100.0)

df["ml_rec_bikes"] = np.ceil(
    (df["total_selected"] / rentals_per_bike_hr) * buffer_factor
).astype(int)
df["hist_rec_bikes"] = np.ceil(
    (df["total_historical_average"] / rentals_per_bike_hr) * buffer_factor
).astype(int)

df["ml_gap_vs_avail"] = available_bikes - df["ml_rec_bikes"]
df["hist_gap_vs_avail"] = available_bikes - df["hist_rec_bikes"]

# ==========================================
# Header & Summary KPIs
# ==========================================
st.title("🚲 Hourly Bike Rental Forecast & Fleet Plan Dashboard")
st.caption(
    "Selected ML Combination: Casual (`log_target_boosting`) + Registered (`squared_error_boosting`) = Total (`total_selected`)"
)

ml_metric_row = metrics[
    (metrics["split"] == "test")
    & (metrics["rider"] == "total")
    & (metrics["model"] == "selected_combination")
].iloc[0]

hist_metric_row = metrics[
    (metrics["split"] == "test")
    & (metrics["rider"] == "total")
    & (metrics["model"] == "historical_average")
].iloc[0]

ml_shortage_hours = int((df["ml_gap_vs_avail"] < 0).sum())
ml_max_shortage = int(max(0, -df["ml_gap_vs_avail"].min()))
hist_shortage_hours = int((df["hist_gap_vs_avail"] < 0).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "ML Avg Recommended Bikes",
    f"{df['ml_rec_bikes'].mean():.1f} bikes/hr",
    delta=f"vs Hist Avg: {df['ml_rec_bikes'].mean() - df['hist_rec_bikes'].mean():+.1f} bikes",
    delta_color="off",
)
k2.metric(
    "Hist Avg Recommended Bikes",
    f"{df['hist_rec_bikes'].mean():.1f} bikes/hr",
    delta=f"Shortage hours: {hist_shortage_hours} hrs",
    delta_color="off",
)
k3.metric(
    "ML Shortage Hours / Max Gap",
    f"{ml_shortage_hours} hrs / {ml_max_shortage} bikes",
    delta=f"Available cap: {available_bikes} bikes",
    delta_color="inverse" if ml_shortage_hours > 0 else "normal",
)
k4.metric(
    "Test Total RMSE (ML vs Hist)",
    f"{ml_metric_row['RMSE']:.2f} vs {hist_metric_row['RMSE']:.2f}",
    delta=f"RMSE reduction {ml_metric_row['RMSE_reduction_pct']:.1f}%",
)

st.divider()

# ==========================================
# Layer 1: Total Rental Forecast & Recommended Bike Plan Comparison
# ==========================================
st.header("1. Core Decision View: Total Rental Forecast & Recommended Fleet Plan")

st.subheader("Chart 1: Hourly Rental Forecast Comparison")
fig_forecast = go.Figure()
fig_forecast.add_trace(
    go.Scatter(
        x=df["timestamp"],
        y=df["cnt"],
        mode="lines",
        name="Actual (cnt)",
        line=dict(color="#1f77b4", width=2),
    )
)
fig_forecast.add_trace(
    go.Scatter(
        x=df["timestamp"],
        y=df["total_selected"],
        mode="lines",
        name="ML Forecast (total_selected)",
        line=dict(color="#ff7f0e", width=2),
    )
)
fig_forecast.add_trace(
    go.Scatter(
        x=df["timestamp"],
        y=df["total_historical_average"],
        mode="lines",
        name="Historical Average (total_historical_average)",
        line=dict(color="#7f7f7f", width=2, dash="dash"),
    )
)
fig_forecast.update_layout(
    xaxis_title="Timestamp",
    yaxis_title="Hourly Rentals",
    hovermode="x unified",
    height=380,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_forecast, use_container_width=True)

st.subheader("Chart 2: Recommended Bike Plan vs. Available Bikes")
fig_plan = go.Figure()
fig_plan.add_trace(
    go.Scatter(
        x=df["timestamp"],
        y=df["ml_rec_bikes"],
        mode="lines+markers",
        name="ML Recommended Bikes",
        line=dict(color="#ff7f0e", width=2),
        marker=dict(size=4),
    )
)
fig_plan.add_trace(
    go.Scatter(
        x=df["timestamp"],
        y=df["hist_rec_bikes"],
        mode="lines",
        name="Historical Avg Recommended Bikes",
        line=dict(color="#7f7f7f", width=2, dash="dash"),
    )
)
fig_plan.add_hline(
    y=available_bikes,
    line_dash="dot",
    line_color="#d62728",
    line_width=2,
    annotation_text=f"Available Bikes ({available_bikes})",
    annotation_position="top left",
)
fig_plan.update_layout(
    xaxis_title="Timestamp",
    yaxis_title="Recommended Bikes",
    hovermode="x unified",
    height=380,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_plan, use_container_width=True)

st.subheader("Hourly Plan Table")
plan_table = df[
    [
        "timestamp",
        "hr",
        "workingday",
        "cnt",
        "total_selected",
        "total_historical_average",
        "ml_rec_bikes",
        "hist_rec_bikes",
        "ml_gap_vs_avail",
        "hist_gap_vs_avail",
    ]
].rename(
    columns={
        "timestamp": "Timestamp",
        "hr": "Hour",
        "workingday": "Working Day",
        "cnt": "Actual Rentals",
        "total_selected": "ML Forecast",
        "total_historical_average": "Hist Avg Forecast",
        "ml_rec_bikes": "ML Recommended Bikes",
        "hist_rec_bikes": "Hist Avg Recommended Bikes",
        "ml_gap_vs_avail": "ML Gap vs. Available",
        "hist_gap_vs_avail": "Hist Avg Gap vs. Available",
    }
)
st.dataframe(plan_table.round(1), use_container_width=True, height=320)

st.divider()

# ==========================================
# Layer 2: Rider Segment Breakdown (Casual vs. Registered)
# ==========================================
st.header("2. Demand Breakdown: Casual vs. Registered Forecast Composition")
st.caption(
    "Shows how `total_selected` is formed by summing separate predictions from Casual (`log_target_boosting`) and Registered (`squared_error_boosting`)."
)

col_left, col_right = st.columns([2, 1])

with col_left:
    fig_stack = go.Figure()
    fig_stack.add_trace(
        go.Bar(
            x=df["timestamp"],
            y=df["registered_squared_error_boosting"],
            name="Registered Forecast (Squared-error Boosting)",
            marker_color="#2ca02c",
        )
    )
    fig_stack.add_trace(
        go.Bar(
            x=df["timestamp"],
            y=df["casual_log_target_boosting"],
            name="Casual Forecast (Log-target Boosting)",
            marker_color="#17becf",
        )
    )
    fig_stack.update_layout(
        barmode="stack",
        title="Hourly Total Forecast Composition (Casual + Registered)",
        xaxis_title="Timestamp",
        yaxis_title="Predicted Rentals",
        hovermode="x unified",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_stack, use_container_width=True)

with col_right:
    hourly_profile = (
        df.groupby("hr")[
            ["casual_log_target_boosting", "registered_squared_error_boosting"]
        ]
        .mean()
        .reset_index()
    )
    fig_hr = go.Figure()
    fig_hr.add_trace(
        go.Scatter(
            x=hourly_profile["hr"],
            y=hourly_profile["registered_squared_error_boosting"],
            mode="lines+markers",
            name="Registered Avg",
            line=dict(color="#2ca02c"),
        )
    )
    fig_hr.add_trace(
        go.Scatter(
            x=hourly_profile["hr"],
            y=hourly_profile["casual_log_target_boosting"],
            mode="lines+markers",
            name="Casual Avg",
            line=dict(color="#17becf"),
        )
    )
    fig_hr.update_layout(
        title="Average Hourly Profile by Rider Type (0–23h)",
        xaxis_title="Hour (0-23)",
        yaxis_title="Avg Predicted Hourly Rentals",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_hr, use_container_width=True)

st.divider()

# ==========================================
# Layer 3: What-If Weather & Time Scenario Simulator
# ==========================================
st.header("3. What-If Scenario Simulator (Custom Weather & Time Inputs)")
st.caption(
    "Enter custom time and weather features to compare real-time ML predictions (Casual + Registered) against Historical Average demand and recommended bike allocations."
)

if artifacts is None:
    st.info(
        "`results/non_atemp_selected_models.joblib` was not found. Export the trained models with `joblib.dump()` in `model_non_atemp.py` and run it once to enable live weather simulation."
    )
else:
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        sim_hr = st.slider("Hour (0–23)", min_value=0, max_value=23, value=17)
        sim_workingday = st.selectbox(
            "Working Day",
            options=[1, 0],
            format_func=lambda x: "1 - Working Day" if x == 1 else "0 - Weekend / Holiday",
        )
        sim_holiday = st.selectbox(
            "Holiday",
            options=[0, 1],
            format_func=lambda x: "0 - No" if x == 0 else "1 - Yes",
        )

    with c2:
        sim_weekday = st.selectbox(
            "Weekday (0 = Sunday)",
            options=list(range(7)),
            index=3,
            format_func=lambda x: [
                "0 (Sunday)",
                "1 (Monday)",
                "2 (Tuesday)",
                "3 (Wednesday)",
                "4 (Thursday)",
                "5 (Friday)",
                "6 (Saturday)",
            ][x],
        )
        sim_mnth = st.slider("Month (1–12)", min_value=1, max_value=12, value=9)
        sim_season = st.selectbox(
            "Season",
            options=[1, 2, 3, 4],
            index=2,
            format_func=lambda x: {
                1: "1 - Spring",
                2: "2 - Summer",
                3: "3 - Fall",
                4: "4 - Winter",
            }[x],
        )

    with c3:
        sim_weathersit = st.selectbox(
            "Weather Situation",
            options=[1, 2, 3, 4],
            index=0,
            format_func=lambda x: {
                1: "1 - Clear / Few Clouds",
                2: "2 - Mist / Cloudy",
                3: "3 - Light Rain / Snow",
                4: "4 - Heavy Rain / Snow",
            }[x],
        )
        sim_yr = st.selectbox(
            "Year Indicator",
            options=[1, 0],
            index=0,
            format_func=lambda x: "1 (2012 Level)" if x == 1 else "0 (2011 Level)",
        )

    with c4:
        # Normalize temperature, humidity, and windspeed to match UCI dataset scale (0 to 1)
        sim_temp_c = st.slider("Temperature (°C)", min_value=-8.0, max_value=39.0, value=24.0, step=0.5)
        sim_hum_pct = st.slider("Relative Humidity (%)", min_value=0, max_value=100, value=55, step=5)
        sim_wind_kmh = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=67.0, value=12.0, step=1.0)

    sim_temp_norm = (sim_temp_c - (-8.0)) / (39.0 - (-8.0))
    sim_hum_norm = sim_hum_pct / 100.0
    sim_wind_norm = sim_wind_kmh / 67.0
    sim_hr_day = sim_hr + 24 * sim_workingday

    input_row = pd.DataFrame(
        [
            {
                "yr": sim_yr,
                "temp": sim_temp_norm,
                "hum": sim_hum_norm,
                "windspeed": sim_wind_norm,
                "hr": sim_hr,
                "weekday": sim_weekday,
                "workingday": sim_workingday,
                "holiday": sim_holiday,
                "season": sim_season,
                "mnth": sim_mnth,
                "weathersit": sim_weathersit,
                "hr_day": sim_hr_day,
            }
        ]
    )

    input_X = input_row[artifacts["features"]]

    # Reverse log1p transform if log_target_boosting is used
    raw_casual_pred = artifacts["casual_model"].predict(input_X)[0]
    if artifacts["casual_model_name"] == "log_target_boosting":
        pred_casual = float(np.clip(np.expm1(raw_casual_pred), 0, None))
    else:
        pred_casual = float(np.clip(raw_casual_pred, 0, None))

    raw_reg_pred = artifacts["registered_model"].predict(input_X)[0]
    if artifacts["registered_model_name"] == "log_target_boosting":
        pred_registered = float(np.clip(np.expm1(raw_reg_pred), 0, None))
    else:
        pred_registered = float(np.clip(raw_reg_pred, 0, None))

    pred_total_ml = pred_casual + pred_registered

    # Lookup Historical Average for the matching (workingday, hr)
    hist_row = artifacts["hist_lookup"][
        (artifacts["hist_lookup"]["workingday"] == sim_workingday)
        & (artifacts["hist_lookup"]["hr"] == sim_hr)
    ].iloc[0]
    pred_hist_casual = float(hist_row["hist_casual"])
    pred_hist_reg = float(hist_row["hist_registered"])
    pred_total_hist = pred_hist_casual + pred_hist_reg

    sim_ml_bikes = int(np.ceil((pred_total_ml / rentals_per_bike_hr) * buffer_factor))
    sim_hist_bikes = int(np.ceil((pred_total_hist / rentals_per_bike_hr) * buffer_factor))
    sim_ml_gap = available_bikes - sim_ml_bikes

    st.markdown("#### Simulation Output Comparison")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric(
        "ML Total Predicted Rentals",
        f"{pred_total_ml:.1f} /hr",
        delta=f"Casual: {pred_casual:.1f} | Reg: {pred_registered:.1f}",
        delta_color="off",
    )
    s2.metric(
        "Historical Avg Predicted Rentals",
        f"{pred_total_hist:.1f} /hr",
        delta=f"ML diff: {pred_total_ml - pred_total_hist:+.1f}",
        delta_color="off",
    )
    s3.metric(
        "ML Recommended Bikes",
        f"{sim_ml_bikes} bikes",
        delta=f"Hist Avg rec: {sim_hist_bikes} bikes",
        delta_color="off",
    )
    s4.metric(
        "Gap vs. Available Bikes",
        f"{sim_ml_gap:+d} bikes",
        delta="Sufficient fleet" if sim_ml_gap >= 0 else f"Need {-sim_ml_gap} more bikes",
        delta_color="normal" if sim_ml_gap >= 0 else "inverse",
    )
