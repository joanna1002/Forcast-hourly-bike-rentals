# Bike Deployment Planner Dashboard — User & Technical Guide

## 1. Purpose of the Dashboard

The **Bike Deployment Planner** is an interactive decision-support dashboard designed for bike-sharing fleet operators. Traditional fleet allocation relies heavily on static historical averages, which often fail to account for day-of-week variations, holidays, and real-time weather conditions. This leads to two costly operational failures:
* **Under-supply during demand surges** (e.g., sunny weekday commutes), resulting in empty docks, lost rides, and dissatisfied customers.
* **Over-supply during low-demand periods** (e.g., rainy or cold days), resulting in idle inventory and unnecessary rebalancing and maintenance costs.

By combining machine learning hourly demand forecasts with operational capacity parameters, this dashboard enables operators to plan a 24-hour deployment schedule, evaluate fleet sufficiency, and quantify the exact operational impact of switching from a historical-average baseline to a weather- and calendar-aware ML forecast.

---

## 2. How to Use the Dashboard

All user controls are located in the **Left Sidebar**, which immediately updates all KPIs, charts, insights, and downloadable schedules on the main screen.

### Step 1: Set Operating Assumptions
* **Available bikes (`F`)**: Enter the total number of bicycles currently available in your fleet for deployment across the target day.
* **Rentals per bike-hour (`u`)**: Enter the average number of rentals a single bike can serve within one hour (default: `1.5`). Higher turnover means fewer bikes are required to serve the same rental volume.

### Step 2: Enter the Date and Weather Forecast
* **Date**: Select the target planning date. The dashboard automatically detects the day of the week (`Monday`–`Sunday`), distinguishes weekends from weekdays, and updates seasonal and monthly indicators.
* **Public holiday**: Check this box if the selected date is a public holiday. Doing so reclassifies a weekday as a non-working day (`workingday = 0`), shifting expected rider behavior from commuter peaks to leisure patterns.
* **Default Daily Weather Forecast**:
  * **Conditions**: Select the expected weather category (`Clear`, `Mist / Cloudy`, `Light Rain / Snow`, or `Heavy Rain / Snow`).
  * **Temp °C**: Set the expected ambient temperature in Celsius (`-8°C` to `39°C`).
  * **Humidity %**: Set the expected relative humidity (`0%` to `100%`).
  * **Wind km/h**: Set the expected wind speed in kilometers per hour (`0` to `67 km/h`).
* **Adjust weather hour by hour (Optional)**: Check this box to open an interactive 24-hour table (`0`–`23h`), allowing you to customize weather conditions, temperature, humidity, or wind speed for specific hours (e.g., simulating an afternoon rainstorm).

### Step 3: Review Charts & Export the Deployment Plan
* Use the radio toggle (**Total / Casual / Registered**) in Section 1 to inspect demand curves across rider segments.
* Inspect Section 2 to check whether your available fleet covers peak demand and where historical-average planning under- or over-allocates bikes.
* Click **Download plan (CSV)** or expand **Hourly plan table** at the bottom to inspect or export the hour-by-hour deployment schedule.

---

## 3. How Predictions Are Generated

Rather than predicting total rentals with a single monolithic model, the dashboard generates forecasts through a **two-stream machine learning pipeline** stored in `results/non_atemp_selected_models.joblib`:

1. **Calendar & Interaction Feature Extraction**:
   * For the selected date, the system generates a 24-row feature matrix covering hours `0` through `23`.
   * Calendar variables (`weekday`, `workingday`, `holiday`, `mnth`, `season`) are derived automatically, along with the interaction feature `hr_day = hr + 24 * workingday` to separate weekday commuter curves from weekend leisure curves.
   * For dates in or after 2012 (including future planning dates beyond the historical 2011–2012 dataset), the year indicator `yr` is anchored at `1` (the 2012 operational baseline).
2. **Weather Normalization**:
   * User-entered weather inputs are scaled to match the training feature range (`[0, 1]`):
     * $	ext{temp}_{	ext{norm}} = rac{	ext{Temp (°C)} - (-8.0)}{39.0 - (-8.0)}$
     * $	ext{hum}_{	ext{norm}} = rac{	ext{Humidity (\%)}}{100.0}$
     * $	ext{windspeed}_{	ext{norm}} = rac{	ext{Wind (km/h)}}{67.0}$
3. **Segmented Model Inference (`Casual` + `Registered`)**:
   * **Casual Riders**: Predicted using a `HistGradientBoostingRegressor` trained on log-transformed counts (`log_target_boosting`) to handle right-skewed leisure spikes, then transformed back via $\hat{y}_{	ext{casual}} = \max(0, \exp(\hat{z}_{	ext{casual}}) - 1)$.
   * **Registered Riders**: Predicted directly using a `HistGradientBoostingRegressor` trained with squared-error loss (`squared_error_boosting`), capturing regular commuter volume: $\hat{y}_{	ext{registered}} = \max(0, \hat{z}_{	ext{registered}})$.
   * **Total ML Forecast**: Computed by summing both segments for each hour $t \in \{0, \dots, 23\}$:
     $$\hat{y}_{	ext{total}, t} = \hat{y}_{	ext{casual}, t} + \hat{y}_{	ext{registered}, t}$$
4. **Historical Average Benchmark**:
   * For comparison, the dashboard looks up the historical mean rentals for the matching `(workingday, hr)` pair from the training set (`hist_lookup`).

---

## 4. Definition of Dashboard Metrics

### Section 1: Forecast Hourly Rentals

| Metric | Formula / Calculation | Operational Meaning |
| :--- | :--- | :--- |
| **ML forecast, hr (avg)** | $rac{1}{24}\sum_{t=0}^{23} \hat{y}_{	ext{total}, t}$ | Average hourly rental demand predicted by the ML model across the 24-hour day. The delta badge shows the percentage difference relative to the historical hourly average. |
| **Historical avg, hr (avg)** | $rac{1}{24}\sum_{t=0}^{23} y_{	ext{hist}, t}$ | Average hourly rental demand based solely on historical `(workingday, hr)` averages without weather or calendar adjustments. |
| **Peak hour (ML)** | $rg\max_{t} \hat{y}_{	ext{total}, t}$ | The specific hour of the day with the highest predicted demand, along with its forecasted rental count. |
| **Casual / registered** | $rac{\sum \hat{y}_{	ext{casual}, t}}{\sum \hat{y}_{	ext{total}, t}} 	ext{ vs. } rac{\sum \hat{y}_{	ext{registered}, t}}{\sum \hat{y}_{	ext{total}, t}}$ | The projected share of daily rentals split between casual users (tourists/leisure riders) and registered members (daily commuters). |

### Section 2: Recommended Bikes in Service

For each hour $t$, the recommended number of bikes in service is calculated by rounding up the ratio of forecasted rentals to bike turnover rate ($u$):
$$B_{	ext{ML}, t} = \left\lceil rac{\hat{y}_{	ext{total}, t}}{u} ightceil, \qquad B_{	ext{hist}, t} = \left\lceil rac{y_{	ext{hist}, t}}{u} ightceil$$

| Metric | Formula / Calculation | Operational Meaning |
| :--- | :--- | :--- |
| **Peak bikes needed (ML)** | $\max_{t \in \{0,\dots,23\}} B_{	ext{ML}, t}$ | The minimum physical fleet size required to fully satisfy demand during the single busiest hour of the day without shortages. |
| **Additional bikes needed (day)** | $	ext{sign}(\Delta 	ext{BH}) \cdot \left\lceil rac{|\Delta 	ext{BH}|}{u} ightceil$, where $\Delta 	ext{BH} = \sum_{t=0}^{23} B_{	ext{ML}, t} - \sum_{t=0}^{23} B_{	ext{hist}, t}$ | Net additional (or reduced) bike capacity needed across the day compared to a historical-average deployment plan, converted from total bike-hour differences (`delta` displays the raw bike-hour difference). |
| **Hours exceeding available bikes** | $\sum_{t=0}^{23} \mathbb{I}(B_{	ext{ML}, t} > F)$ | Number of hours in the day where recommended bikes exceed your `Available bikes (F)` cap, indicating potential stockouts. Displays `0` (`available bikes sufficient`) when fleet capacity covers all hours. |

### Hourly Plan Table & CSV Columns
* **ML Casual / ML Registered / ML Total Forecast**: Hourly predicted rental counts by segment and in total.
* **Hist Avg Forecast**: Baseline historical average rentals for that hour and day type.
* **Hist Avg Bikes / ML Recommended Bikes**: Hourly fleet size required under the historical baseline vs. the ML forecast.
* **Available Bikes**: Your configured fleet cap (`F`).
* **Gap vs Available Bikes**: $F - B_{	ext{ML}, t}$. Positive values indicate surplus bikes; negative values indicate the exact number of additional bikes needed during that hour to prevent shortages.
