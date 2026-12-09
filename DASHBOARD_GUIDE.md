# Bike Deployment Planner Dashboard — User Guide

## 1. Purpose of the Dashboard

The **Bike Deployment Planner** is an interactive decision-support dashboard for bike-sharing operators. Traditional bike allocation relies on static historical averages that ignore day-of-week differences, public holidays, and changing weather. That causes two operational problems:
* **Under-supply during demand surges** (e.g., warm, clear weekday commutes), leading to empty stations and missed rides.
* **Over-supply during low-demand periods** (e.g., rainy or cold days), leaving bikes sitting unused on the street.

By combining a weather- and calendar-aware machine learning demand forecast with fleet capacity settings, optional safety buffers for busy surprises, and a 90-day held-out policy replay, the dashboard helps you plan an hour-by-hour deployment schedule and compare it against a past-average baseline.

---

## 2. How to Use the Dashboard

All controls live in the **Left Sidebar** and immediately update all KPIs, charts, tables, and the historical decision replay.

### Step 1: Configure `Your fleet`
* **Available bikes (`F`)**: Total number of bikes you can put on the street for the target day (`0` to `10,000`, default `1000`, step `50`).
* **Rides each bike handles per hour (`u`)**: Average number of rides one bike can serve in an hour (`0.1` to `10.0`, default `1.5`, step `0.1`). Higher turnover means fewer bikes are needed for the same ride volume.
* **Plan extra bikes for busy surprises**: Checkbox (enabled by default) that adds an extra-bike buffer each hour, sized from how far past forecasts fell short during calibration.
* **Aim for enough bikes in** ($\tau$): Service-level slider (`50%`, `70%`, `80%`, `90%`, `95%`, or `99%` of hours; default `90% of hours`). Higher targets reduce missed rides but put more unused bikes on the street. This target also drives the buffered plans in Section 3.
* **How costly is a missed ride?** (`c`): Cost-ratio slider (`1x` to `10x`, default `3x`). Sets how painful one missed ride is compared with one bike sitting unused for an hour (e.g., `3x` means 1 missed ride costs as much as 3 unused bike-hours in Section 3).

### Step 2: Configure `Day and weather`
* **Date**: Select the planning date (default `2012-10-15`). The sidebar automatically shows the weekday name and day status (`working day`, `weekend`, or `public holiday`).
* **Public holiday**: Check this box if the date is a public holiday. That sets `holiday = 1` and `workingday = 0`, shifting demand from commuter peaks to leisure patterns.
* **Conditions**: Select the expected weather category (`Clear`, `Mist / Cloudy`, `Light Rain / Snow`, or `Heavy Rain / Snow`; default `Clear`).
* **Temp °C**: Expected temperature in Celsius (`-8°C` to `39°C`, default `20°C`).
* **Humidity %**: Expected relative humidity (`0%` to `100%`, default `60%`).
* **Wind km/h**: Expected wind speed (`0` to `67 km/h`, default `12 km/h`).
* **Adjust weather hour by hour**: Optional checkbox that opens an editable 24-hour table (`Hour` `0`–`23`, `Weather`, `Temp °C`, `Humidity %`, `Wind km/h`) to customize weather for specific hours (such as an afternoon storm).

### Step 3: Review Plans, Export, and Check Past Performance
* **Section 1 (`1. Expected rides by hour`)**: Use the radio buttons (**All riders** / **Casual riders** / **Members**) to compare weather-aware demand against the past average across `0h`–`23h`.
* **Section 2 (`2. Bikes to put on the street`)**: Check peak bikes needed, total bike-hour difference vs. the past-average plan, and any hours where recommended bikes exceed your fleet.
* **Hourly plan & export**: Click **Download plan (spreadsheet)** to save a CSV (`bike_deployment_plan_YYYY-MM-DD.csv`), or expand **Hour-by-hour plan** to inspect all 24 hours in the browser.
* **Section 3 (`3. How each plan would have done on past days`)**: Review the 90-day held-out replay and cost-sensitivity curve to see which deployment policy performs best under your fleet and cost settings.

---

## 3. How Predictions & Fleet Sizing Work

### Demand Forecasting (`results/non_atemp_selected_models.joblib`)
The dashboard predicts `casual` and `registered` rides separately using a two-stream pipeline (if the model file is unavailable, it falls back to average profiles in `results/non_atemp_test_predictions.csv` and displays a warning):
1. **Calendar & Interaction Features**: Builds a 24-row matrix for hours `0`–`23` with `yr` (`0` for `<= 2011`, `1` for `>= 2012`), `mnth`, `season`, `weekday` (UCI `0` = Sunday through `6` = Saturday), `workingday`, `holiday`, and `hr_day = hr + 24 * workingday`.
2. **Weather Normalization**: Scales user inputs to `[0, 1]` using the dataset bounds:
   * `temp = (Temp °C - (-8)) / (39 - (-8))`
   * `hum = Humidity % / 100`
   * `windspeed = Wind km/h / 67`
   * `weathersit` mapped to `1`–`4`
3. **Stream Aggregation & Benchmark**: Applies `expm1` when a model stream was trained with `log_target_boosting`, clips predictions at `0`, and sums `casual + registered` to get total expected rides. For comparison, `hist_lookup` retrieves historical mean rides for the matching `(workingday, hr)`.

### Extra-Bike Buffer & Hourly Bike Formula
* When **Plan extra bikes for busy surprises** is checked (and `results/non_atemp_test_predictions.csv` is present), the dashboard computes the $\tau$-quantile of September 2012 forecast errors (`cnt - predicted`) separately for the weather-aware forecast (`ml_buffer`) and the past average (`hist_buffer`). When unchecked, both buffers are `0`.
* For each hour $t$, recommended bikes are rounded up to whole bikes:
  $$\text{bikes}_t = \left\lceil \frac{\max(\text{expected\_rides}_t + \text{buffer},\ 0)}{u} \right\rceil$$

---

## 4. Dashboard Sections & Metric Definitions

### Section 1: `1. Expected rides by hour`

| Element | Meaning |
| :--- | :--- |
| **Expected rides per hour** | Average hourly rides predicted by the weather-aware model over the 24-hour day; the delta shows `% vs past average`. |
| **Past average per hour** | Average hourly rides from the historical `(workingday, hr)` baseline without weather or calendar adjustments. |
| **Busiest hour** | Hour (`HH:00`) with the highest predicted demand; the delta shows total predicted rides in that hour. |
| **Casual riders / members** | Share of total predicted daily rides split between casual riders and registered members. |
| **Hourly demand chart** | Line chart comparing **Weather-aware forecast** vs. **Past average** for **All riders**, **Casual riders**, or **Members**. |

### Section 2: `2. Bikes to put on the street`

| Element | Meaning |
| :--- | :--- |
| **Most bikes needed at once** | Highest hourly recommended bike count across the 24-hour plan (`max`). |
| **Bike-hours vs past-average plan** | Net difference in total daily bike-hours (`recommended - past-average plan`); the delta shows the percentage change. One bike-hour equals one bike on the street for one hour. |
| **Hours short of bikes** | Number of hours where recommended bikes exceed `Available bikes`. Displays `0` (`your fleet covers every hour`) when your fleet is sufficient all day. |
| **Hourly bikes chart & info box** | Compares **Past average**, **Weather-aware forecast**, and the dashed **Your fleet** cap line, plus a summary of how many hours the past-average plan puts out too few or too many bikes. |

### Hour-by-Hour Plan Table & CSV Columns
* **Date / Hour**: Planning date (`YYYY-MM-DD`) and hour (`00:00`–`23:00`).
* **Conditions / Temp (°C)**: Weather category and temperature used for each hour.
* **Expected casual rides / Expected member rides / Expected rides**: Weather-aware hourly ride forecasts.
* **Past average rides**: Historical `(workingday, hr)` average rides.
* **Bikes (past-average plan) / Recommended bikes**: Hourly bikes required under the past-average plan vs. the weather-aware plan (including the extra-bike buffer if enabled).
* **Your fleet**: Configured `Available bikes` cap (`F`).
* **Spare bikes (negative = short)**: `Your fleet - Recommended bikes`; negative values show the exact bike shortfall in that hour.

### Section 3: `3. How each plan would have done on past days`

This section replays **October–December 2012** (90 held-out days unseen during model training and unseen during September 2012 buffer calibration) under your current sidebar inputs (`F`, `u`, $\tau$, and `c`). It compares four plans:
1. `Past average`
2. `Past average + extra bikes`
3. `Weather-aware forecast`
4. `Weather-aware forecast + extra bikes`

For each hour in the replay, deployed bikes are capped at your fleet (`min(F, ceil(max(pred + buffer, 0) / u))`), yielding missed rides (`max(actual - u * bikes, 0)`), unused bike-hours (`max(bikes - actual / u, 0)`), and:
$$\text{Overall cost} = \text{int}\left(c \times \sum \text{missed rides} + \sum \text{unused bike-hours}\right)$$

| Element | Meaning |
| :--- | :--- |
| **Best plan at your settings** | Plan with the lowest `Overall cost` under your current sidebar settings. |
| **Hours with enough bikes (recommended plan)** | Share of replay hours with zero missed rides under `Weather-aware forecast + extra bikes`, with point difference vs. `Past average + extra bikes`. |
| **Less bike time than past average + extra bikes** | Percentage reduction in total `Bike-hours on the street` achieved by `Weather-aware forecast + extra bikes` vs. `Past average + extra bikes`, with raw bike-hour savings in the delta. |
| **Comparison table** | Shows `Plan`, `Extra rides planned for, per hour`, `Missed rides %`, `Unused bike-hours`, `Hours with enough bikes %`, `Bike-hours on the street`, and `Overall cost` (lowest cost highlighted). |
| **Sensitivity chart** | Plots `Overall cost` across missed-ride cost ratios `1x`–`10x` for all four plans, with a vertical dashed marker at your current slider setting and an info box noting if/when the cheapest plan switches. |
| **What these numbers assume** | Expandable summary of modeling and replay caveats (censored station demand, city-wide aggregation, user-supplied fleet/cost parameters, September 2012 calibration vs. Oct–Dec 2012 evaluation, symmetric buffering, and historical simulation vs. live rollout). |
