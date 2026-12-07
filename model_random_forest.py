"""Random Forest and Ridge comparison under the same protocol as model_non_atemp.py.

Same features (no atemp), same expanding validation windows, same Sep-Dec 2012
test period. Random Forest hyperparameters are tuned on the validation windows
only (lowest mean RMSE), then refit on all training data and scored on test.
Ridge is rerun here without atemp so every model type is compared on equal terms.

Run after clean.py and model_non_atemp.py:
    python3 model_random_forest.py
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model_non_atemp import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    OUTPUT,
    TARGETS,
    TEST_CUTOFF,
    VALIDATION_WINDOWS,
    historical_average,
    score,
)

# Trees split on ordered integers directly, so the forest uses the raw
# features (hr, mnth, weathersit, ...) instead of one-hot columns.
RF_GRID = {
    "max_features": [0.5, 1.0],
    "min_samples_leaf": [1, 5],
    "log_target": [False, True],
}
N_TREES = 200


def rf_configs():
    keys = list(RF_GRID)
    for values in itertools.product(*(RF_GRID[k] for k in keys)):
        config = dict(zip(keys, values))
        config["name"] = (
            f"rf_mf{config['max_features']}_leaf{config['min_samples_leaf']}"
            f"_{'log' if config['log_target'] else 'raw'}"
        )
        yield config


def fit_rf(config, train, target):
    model = RandomForestRegressor(
        n_estimators=N_TREES,
        max_features=config["max_features"],
        min_samples_leaf=config["min_samples_leaf"],
        n_jobs=-1,
        random_state=42,
    )
    y = train[target]
    if config["log_target"]:
        y = np.log1p(y)
    return model.fit(train[FEATURES], y)


def predict_rf(config, model, frame):
    estimate = model.predict(frame[FEATURES])
    if config["log_target"]:
        estimate = np.expm1(estimate)
    return np.maximum(estimate, 0)


def fit_ridge(train, target):
    inputs = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numeric", StandardScaler(), NUMERIC),
        ]
    )
    return make_pipeline(inputs, Ridge(alpha=10)).fit(train[FEATURES], train[target])


def predict_ridge(model, frame):
    return np.maximum(model.predict(frame[FEATURES]), 0)


def validation_results(data):
    rows = []
    for start, end in VALIDATION_WINDOWS:
        train = data[data["timestamp"] < start]
        valid = data[(data["timestamp"] >= start) & (data["timestamp"] < end)]
        for target in TARGETS:
            base = {"validation_start": start, "validation_end": end, "rider": target}
            rows.append(
                {**base, "model": "historical_average",
                 **score(valid[target], historical_average(train, valid, target))}
            )
            ridge = fit_ridge(train, target)
            rows.append(
                {**base, "model": "ridge",
                 **score(valid[target], predict_ridge(ridge, valid))}
            )
            for config in rf_configs():
                model = fit_rf(config, train, target)
                rows.append(
                    {**base, "model": config["name"],
                     **score(valid[target], predict_rf(config, model, valid))}
                )
            print(f"  validated {target} {start.date()} to {end.date()}")
    return pd.DataFrame(rows)


def summarize(validation):
    return (
        validation.groupby(["rider", "model"], as_index=False)
        .agg(
            mean_MAE=("MAE", "mean"),
            mean_RMSE=("RMSE", "mean"),
            mean_R2=("R2", "mean"),
            mean_error=("mean_error", "mean"),
        )
        .sort_values(["rider", "mean_RMSE"])
    )


def best_rf_config(summary, rider):
    rf_rows = summary[(summary["rider"] == rider) & summary["model"].str.startswith("rf_")]
    best_name = rf_rows.loc[rf_rows["mean_RMSE"].idxmin(), "model"]
    return next(c for c in rf_configs() if c["name"] == best_name)


def final_results(data, summary):
    train = data[data["timestamp"] < TEST_CUTOFF]
    test = data[data["timestamp"] >= TEST_CUTOFF]
    predictions = test[["timestamp", "workingday", "hr", *TARGETS, "cnt"]].copy()
    rows, importance_rows, chosen = [], [], {}
    totals = {"train": {}, "test": {}}

    for target in TARGETS:
        config = best_rf_config(summary, target)
        chosen[target] = config["name"]
        rf = fit_rf(config, train, target)
        ridge = fit_ridge(train, target)
        estimates = {
            "historical_average": (
                historical_average(train, train, target),
                historical_average(train, test, target),
            ),
            "ridge": (predict_ridge(ridge, train), predict_ridge(ridge, test)),
            "random_forest": (
                predict_rf(config, rf, train),
                predict_rf(config, rf, test),
            ),
        }
        for split, frame, pos in [("train", train, 0), ("test", test, 1)]:
            base_rmse = score(frame[target], estimates["historical_average"][pos])["RMSE"]
            for name, pair in estimates.items():
                result = score(frame[target], pair[pos])
                rows.append(
                    {"split": split, "rider": target, "model": name, **result,
                     "RMSE_reduction_pct": 100 * (1 - result["RMSE"] / base_rmse)}
                )
                totals[split][name] = totals[split].get(name, 0) + pair[pos]
        for name, (_, est) in estimates.items():
            predictions[f"{target}_{name}"] = est

        # Permutation importance on the held-out period, in original units.
        imp = permutation_importance(
            _UnitWrapper(config, rf), test[FEATURES], test[target],
            scoring="neg_root_mean_squared_error", n_repeats=5,
            random_state=42, n_jobs=1,
        )
        for feature, mean, std in zip(FEATURES, imp.importances_mean, imp.importances_std):
            importance_rows.append(
                {"rider": target, "feature": feature,
                 "rmse_increase_mean": mean, "rmse_increase_std": std}
            )

    for split, frame in [("train", train), ("test", test)]:
        base_rmse = score(frame["cnt"], totals[split]["historical_average"])["RMSE"]
        for name, est in totals[split].items():
            result = score(frame["cnt"], est)
            rows.append(
                {"split": split, "rider": "total", "model": name, **result,
                 "RMSE_reduction_pct": 100 * (1 - result["RMSE"] / base_rmse)}
            )
            if split == "test":
                predictions[f"total_{name}"] = est

    importance = pd.DataFrame(importance_rows).sort_values(
        ["rider", "rmse_increase_mean"], ascending=[True, False]
    )
    return pd.DataFrame(rows), predictions, importance, chosen


class _UnitWrapper(RegressorMixin, BaseEstimator):
    """Lets permutation_importance score a log-target forest in rental units."""

    def __init__(self, config, model):
        self.config, self.model = config, model

    def fit(self, X, y):
        return self

    def predict(self, X):
        estimate = self.model.predict(X)
        if self.config["log_target"]:
            estimate = np.expm1(estimate)
        return np.maximum(estimate, 0)


def combined_comparison(rf_summary):
    """One table of mean validation RMSE for every model type, both scripts."""
    boosting_path = OUTPUT / "non_atemp_validation_summary.csv"
    frames = [rf_summary]
    if boosting_path.is_file():
        boosting = pd.read_csv(boosting_path)
        frames.append(boosting[boosting["model"] != "historical_average"])
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["rider", "mean_RMSE"])


def main():
    cleaned = OUTPUT / "clean_hourly.csv"
    if not cleaned.is_file():
        raise SystemExit("Run python3 clean.py before model_random_forest.py.")

    data = pd.read_csv(cleaned, parse_dates=["timestamp"]).sort_values("timestamp")
    data["hr_day"] = data["hr"] + 24 * data["workingday"]

    print("Expanding-window validation (Random Forest grid + Ridge):")
    validation = validation_results(data)
    summary = summarize(validation)
    metrics, predictions, importance, chosen = final_results(data, summary)
    comparison = combined_comparison(summary)

    validation.to_csv(OUTPUT / "random_forest_validation_metrics.csv", index=False)
    summary.to_csv(OUTPUT / "random_forest_validation_summary.csv", index=False)
    metrics.to_csv(OUTPUT / "random_forest_train_test_metrics.csv", index=False)
    predictions.to_csv(OUTPUT / "random_forest_test_predictions.csv", index=False)
    importance.to_csv(OUTPUT / "random_forest_permutation_importance.csv", index=False)
    comparison.to_csv(OUTPUT / "all_models_validation_comparison.csv", index=False)

    print("\nChosen Random Forest per rider (by mean validation RMSE):")
    for rider, name in chosen.items():
        print(f"  {rider}: {name}")
    print("\nAll model types, mean validation RMSE:")
    print(comparison[["rider", "model", "mean_RMSE", "mean_R2"]].round(3).to_string(index=False))
    print("\nTrain/test metrics:")
    print(metrics.round(3).to_string(index=False))
    print("\nTop permutation importance (test RMSE increase):")
    print(importance.groupby("rider").head(5).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
