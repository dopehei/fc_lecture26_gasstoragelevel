"""Chronological drop-column feature importance for German gas storage.

Each test-day model is refit on observations available by that date. The target
is the next day's observed storage-level change, measured in percentage points.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FILES = {
    "storage": (
        "Verlauf_Gasspeicher_Fullstande_Deutschland_DE_01.01.2022_27.11.2026_"
        "14_Tage_Prognose (1).csv"
    ),
    "imports": "Gasimporte_nach_Deutschland_Deutschland_DE_01.01.2022_14.11.2026.csv",
    "exports": "Gasexporte_aus_Deutschland_Deutschland_DE_01.01.2022_14.11.2026.csv",
    "consumption": "Gasverbrauch_Quellen_Deutschland_DE_01.01.2022_13.11.2026.csv",
}
CONTROL = ["storage_pct"]
GROUPS = {
    "Temperature": ["temperature_c"],
    "Gas consumption": ["consumption_twh"],
    "Gas imports": ["imports_gwh"],
    "Gas exports": ["exports_gwh"],
    "Annual seasonality": ["season_sin", "season_cos"],
}
MODEL_GROUPS = {
    "Model A (without consumption)": [
        "Temperature",
        "Gas imports",
        "Gas exports",
        "Annual seasonality",
    ],
    "Model B (with consumption)": list(GROUPS),
}
TEMPERATURE_MODELS = {
    "Model A (without consumption, with temperature)": CONTROL
    + GROUPS["Temperature"]
    + GROUPS["Gas imports"]
    + GROUPS["Gas exports"]
    + GROUPS["Annual seasonality"],
    "Model C (without consumption or temperature)": CONTROL
    + GROUPS["Gas imports"]
    + GROUPS["Gas exports"]
    + GROUPS["Annual seasonality"],
    "Model B (with consumption and temperature)": CONTROL
    + GROUPS["Temperature"]
    + GROUPS["Gas consumption"]
    + GROUPS["Gas imports"]
    + GROUPS["Gas exports"]
    + GROUPS["Annual seasonality"],
    "Model B (with consumption, without temperature)": CONTROL
    + GROUPS["Gas consumption"]
    + GROUPS["Gas imports"]
    + GROUPS["Gas exports"]
    + GROUPS["Annual seasonality"],
}
TEST_START = pd.Timestamp("2025-01-01")
TEST_END = pd.Timestamp("2026-11-12")
WINTER_ORIGIN_YEARS = (2023, 2024, 2025)
HORIZON_DAYS = (7, 30, 60)


def load_series(key: str, columns: list[str], rename: dict[str, str]) -> pd.DataFrame:
    """Load only observed columns; skip the CSV separator declaration row."""
    frame = pd.read_csv(
        HERE / FILES[key],
        sep=";",
        decimal=",",
        skiprows=1,
        usecols=["Datum / Label", *columns],
    )
    frame["date"] = pd.to_datetime(frame.pop("Datum / Label"), dayfirst=True)
    return frame.rename(columns=rename).set_index("date")


def load_data() -> pd.DataFrame:
    """Join observed inputs and create annual sine/cosine seasonality."""
    frames = [
        load_series(
            "storage",
            ["Füllstand (%)", "Temperatur (°C)"],
            {"Füllstand (%)": "storage_pct", "Temperatur (°C)": "temperature_c"},
        ),
        load_series(
            "imports",
            ["Importe gesamt (GWh/Tag)"],
            {"Importe gesamt (GWh/Tag)": "imports_gwh"},
        ),
        load_series(
            "exports",
            ["Exporte gesamt (GWh/Tag)"],
            {"Exporte gesamt (GWh/Tag)": "exports_gwh"},
        ),
        load_series(
            "consumption",
            ["Gasverbrauch (TWh/Tag)"],
            {"Gasverbrauch (TWh/Tag)": "consumption_twh"},
        ),
    ]
    data = pd.concat(frames, axis=1).sort_index()
    calendar = pd.date_range(data.index.min(), data.index.max(), freq="D", name="date")
    data = data.reindex(calendar)
    angle = 2 * np.pi * (data.index.day_of_year.to_numpy() - 1) / 365.25
    data["season_sin"] = np.sin(angle)
    data["season_cos"] = np.cos(angle)
    return data


def fit_predict(train: pd.DataFrame, test_row: pd.Series, features: list[str]) -> float:
    """Fit standardized OLS on training rows and predict one daily change."""
    train_x = train[features].to_numpy(dtype=float)
    test_x = test_row[features].to_numpy(dtype=float)
    means = train_x.mean(axis=0)
    scales = train_x.std(axis=0, ddof=1)
    scales[~np.isfinite(scales) | (scales == 0)] = 1.0
    standardized_train = (train_x - means) / scales
    standardized_test = (test_x - means) / scales
    design_train = np.column_stack([np.ones(len(train_x)), standardized_train])
    design_test = np.r_[1.0, standardized_test]
    coefficients = np.linalg.lstsq(design_train, train["target_delta"].to_numpy(), rcond=None)[0]
    return float(design_test @ coefficients)


def build_samples(data: pd.DataFrame) -> pd.DataFrame:
    """Use common complete cases so both models share identical dates."""
    all_features = CONTROL + [column for columns in GROUPS.values() for column in columns]
    samples = data[all_features].copy()
    samples["target_delta"] = data["storage_pct"].shift(-1) - data["storage_pct"]
    samples["target_date"] = pd.Series(data.index + pd.Timedelta(days=1), index=data.index)
    return samples.dropna(subset=all_features + ["target_delta"])


def run_analysis(samples: pd.DataFrame) -> pd.DataFrame:
    """Create rolling-origin predictions, refitting at each forecast date."""
    test = samples.loc[(samples.index >= TEST_START) & (samples.index <= TEST_END)]
    records = []
    for forecast_date, test_row in test.iterrows():
        # Only rows whose next-day outcome is known by this forecast date train the model.
        train = samples.loc[samples["target_date"] <= forecast_date]
        if train.empty:
            continue
        for model_name, group_names in MODEL_GROUPS.items():
            full_features = CONTROL + [
                column for group_name in group_names for column in GROUPS[group_name]
            ]
            candidates = [("Full model", full_features)]
            for group_name in group_names:
                removed = set(GROUPS[group_name])
                remaining = [column for column in full_features if column not in removed]
                candidates.append((f"Without {group_name}", remaining))
            for candidate, features in candidates:
                prediction = fit_predict(train, test_row, features)
                target_date = test_row["target_date"]
                records.append(
                    {
                        "forecast_date": forecast_date,
                        "target_date": target_date,
                        "season": "Winter (Nov-Mar)"
                        if target_date.month in {11, 12, 1, 2, 3}
                        else "Summer (Apr-Oct)",
                        "model": model_name,
                        "candidate": candidate,
                        "actual_delta": float(test_row["target_delta"]),
                        "prediction_delta": prediction,
                    }
                )
    predictions = pd.DataFrame(records)
    predictions["absolute_error"] = (
        predictions["actual_delta"] - predictions["prediction_delta"]
    ).abs()
    return predictions


def summarize(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate full/drop-column MAE and within-model ranks."""
    rows = []
    seasonal_rows = []
    for model_name, group_names in MODEL_GROUPS.items():
        model_predictions = predictions.loc[predictions["model"].eq(model_name)]
        full_mae = model_predictions.loc[
            model_predictions["candidate"].eq("Full model"), "absolute_error"
        ].mean()
        for group_name in group_names:
            dropped_mae = model_predictions.loc[
                model_predictions["candidate"].eq(f"Without {group_name}"),
                "absolute_error",
            ].mean()
            rows.append(
                {
                    "Model": model_name,
                    "Variable removed": group_name,
                    "Full model MAE (pp)": full_mae,
                    "MAE without variable (pp)": dropped_mae,
                    "Change in MAE (pp)": dropped_mae - full_mae,
                    "Relative change (% of full MAE)": 100 * (dropped_mae - full_mae) / full_mae,
                }
            )
            for season_name in ("Winter (Nov-Mar)", "Summer (Apr-Oct)"):
                season_predictions = model_predictions.loc[
                    model_predictions["season"].eq(season_name)
                ]
                season_full = season_predictions.loc[
                    season_predictions["candidate"].eq("Full model"), "absolute_error"
                ].mean()
                season_dropped = season_predictions.loc[
                    season_predictions["candidate"].eq(f"Without {group_name}"),
                    "absolute_error",
                ].mean()
                seasonal_rows.append(
                    {
                        "Model": model_name,
                        "Season": season_name,
                        "Variable removed": group_name,
                        "Full model MAE (pp)": season_full,
                        "MAE without variable (pp)": season_dropped,
                        "Change in MAE (pp)": season_dropped - season_full,
                        "Test days": int(season_predictions["target_date"].nunique()),
                    }
                )
    overall = pd.DataFrame(rows)
    overall["Importance rank"] = (
        overall.groupby("Model")["Change in MAE (pp)"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    seasonal = pd.DataFrame(seasonal_rows)
    seasonal["Importance rank"] = (
        seasonal.groupby(["Model", "Season"])["Change in MAE (pp)"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    return overall, seasonal


def fit_linear(train: pd.DataFrame, features: list[str]) -> dict[str, object]:
    """Fit standardized OLS once using training information available at origin."""
    train_x = train[features].to_numpy(dtype=float)
    means = train_x.mean(axis=0)
    scales = train_x.std(axis=0, ddof=1)
    scales[~np.isfinite(scales) | (scales == 0)] = 1.0
    design = np.column_stack([np.ones(len(train_x)), (train_x - means) / scales])
    coefficients = np.linalg.lstsq(design, train["target_delta"].to_numpy(), rcond=None)[0]
    return {"features": features, "means": means, "scales": scales, "coefficients": coefficients}


def predict_fitted(model: dict[str, object], row: pd.Series) -> float:
    """Predict a one-day storage change from a fitted candidate model."""
    features = model["features"]
    scaled = (row[features].to_numpy(dtype=float) - model["means"]) / model["scales"]
    return float(np.r_[1.0, scaled] @ model["coefficients"])


def estimate_future_input(
    climate: pd.DataFrame,
    recent: pd.DataFrame,
    column: str,
    target_date: pd.Timestamp,
) -> float:
    """Use the notebook's seasonal median and rolling recent median estimator."""
    observed = climate[column].dropna()
    if observed.empty:
        return float("nan")
    target_day = target_date.day_of_year
    distance = np.abs(observed.index.day_of_year.to_numpy() - target_day)
    distance = np.minimum(distance, 366 - distance)
    seasonal = observed.iloc[np.flatnonzero(distance <= 14)].median()
    recent_level = recent[column].dropna().tail(14).median()
    if pd.isna(seasonal):
        return float(recent_level)
    return float(0.75 * seasonal + 0.25 * recent_level)


def recursive_storage_path(
    data: pd.DataFrame,
    origin: pd.Timestamp,
    target_dates: list[pd.Timestamp],
    model: dict[str, object],
) -> pd.Series:
    """Forecast storage recursively without using any post-origin observations."""
    input_columns = ["temperature_c", "consumption_twh", "imports_gwh", "exports_gwh"]
    climate = data.loc[:origin, input_columns].copy()
    recent = climate.copy()
    current = data.loc[origin].copy()
    path = {origin: float(current["storage_pct"])}
    for next_date in pd.date_range(origin + pd.Timedelta(days=1), max(target_dates), freq="D"):
        row = current.copy()
        delta = predict_fitted(model, row)
        next_storage = float(np.clip(current["storage_pct"] + delta, 0.0, 100.0))
        path[next_date] = next_storage
        future_inputs = {
            column: estimate_future_input(climate, recent, column, next_date)
            for column in input_columns
        }
        angle = 2 * np.pi * (next_date.day_of_year - 1) / 365.25
        current = pd.Series(
            {
                "storage_pct": next_storage,
                **future_inputs,
                "season_sin": np.sin(angle),
                "season_cos": np.cos(angle),
            }
        )
        recent.loc[next_date] = future_inputs
    return pd.Series(path, name="predicted_storage_pct")


def candidate_specs(model_name: str, group_names: list[str]) -> list[tuple[str, list[str]]]:
    """Return full and one-group-dropped candidates, keeping storage as control."""
    full_features = CONTROL + [
        column for group_name in group_names for column in GROUPS[group_name]
    ]
    candidates = [("Full model", full_features)]
    for group_name in group_names:
        removed = set(GROUPS[group_name])
        remaining = [column for column in full_features if column not in removed]
        candidates.append((f"Without {group_name}", remaining))
    return candidates


def rolling_horizon_analysis(samples: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Score recursive storage forecasts across winter origins and horizons."""
    rows = []
    for year in WINTER_ORIGIN_YEARS:
        origin = pd.Timestamp(year, 11, 13)
        fixed_dates = [pd.Timestamp(year, 12, 31), pd.Timestamp(year + 1, 2, 8)]
        horizon_dates = [origin + pd.Timedelta(days=days) for days in HORIZON_DAYS]
        target_dates = sorted(set(fixed_dates + horizon_dates))
        if origin not in data.index or pd.isna(data.loc[origin, "storage_pct"]):
            continue
        train = samples.loc[samples["target_date"] <= origin]
        if train.empty:
            continue
        for model_name, group_names in MODEL_GROUPS.items():
            for candidate, features in candidate_specs(model_name, group_names):
                fitted = fit_linear(train, features)
                path = recursive_storage_path(data, origin, target_dates, fitted)
                for target_date in target_dates:
                    actual = data.loc[target_date, "storage_pct"]
                    if pd.isna(actual):
                        continue
                    if target_date in horizon_dates:
                        horizon_name = f"{HORIZON_DAYS[horizon_dates.index(target_date)]}-day"
                    elif target_date == fixed_dates[0]:
                        horizon_name = "December 31"
                    else:
                        horizon_name = "February 8"
                    rows.append(
                        {
                            "origin": origin,
                            "target_date": target_date,
                            "horizon": horizon_name,
                            "model": model_name,
                            "candidate": candidate,
                            "absolute_error_pp": abs(float(path.loc[target_date]) - float(actual)),
                        }
                    )
    scores = pd.DataFrame(rows)
    candidate_mae = scores.groupby(["horizon", "model", "candidate"], as_index=False).agg(
        MAE_pp=("absolute_error_pp", "mean"), Origins=("origin", "nunique")
    )
    full = candidate_mae.loc[candidate_mae["candidate"].eq("Full model")].rename(
        columns={"MAE_pp": "Full model MAE_pp"}
    )[["horizon", "model", "Full model MAE_pp"]]
    reduced = candidate_mae.loc[~candidate_mae["candidate"].eq("Full model")].merge(
        full, on=["horizon", "model"], how="left", validate="many_to_one"
    )
    reduced["Change in MAE_pp"] = reduced["MAE_pp"] - reduced["Full model MAE_pp"]
    return reduced.sort_values(["model", "horizon", "candidate"])


def temperature_importance_analysis(samples: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Compare temperature ablation on matched daily and recursive test origins."""
    rows = []
    daily_test = samples.loc[(samples.index >= TEST_START) & (samples.index <= TEST_END)]

    # All three models use the same test dates and expanding training cutoffs.
    for forecast_date, test_row in daily_test.iterrows():
        train = samples.loc[samples["target_date"] <= forecast_date]
        for model_name, features in TEMPERATURE_MODELS.items():
            prediction = fit_predict(train, test_row, features)
            actual = float(test_row["target_delta"])
            rows.append(
                {
                    "Horizon": "1-day",
                    "Model": model_name,
                    "Origin": forecast_date,
                    "absolute_error_pp": abs(prediction - actual),
                }
            )

    # The multi-day test shares the existing Nov 13 winter origins and future-input estimator.
    for year in WINTER_ORIGIN_YEARS:
        origin = pd.Timestamp(year, 11, 13)
        fixed_dates = [pd.Timestamp(year, 12, 31), pd.Timestamp(year + 1, 2, 8)]
        horizon_dates = [origin + pd.Timedelta(days=days) for days in HORIZON_DAYS]
        targets = sorted(set(fixed_dates + horizon_dates))
        train = samples.loc[samples["target_date"] <= origin]
        for model_name, features in TEMPERATURE_MODELS.items():
            fitted = fit_linear(train, features)
            path = recursive_storage_path(data, origin, targets, fitted)
            for target_date in targets:
                actual = data.loc[target_date, "storage_pct"]
                if pd.isna(actual):
                    continue
                if target_date in horizon_dates:
                    horizon = f"{HORIZON_DAYS[horizon_dates.index(target_date)]}-day"
                elif target_date == fixed_dates[0]:
                    horizon = "December 31"
                else:
                    horizon = "February 8"
                rows.append(
                    {
                        "Horizon": horizon,
                        "Model": model_name,
                        "Origin": origin,
                        "absolute_error_pp": abs(float(path.loc[target_date]) - float(actual)),
                    }
                )

    scores = pd.DataFrame(rows)
    summary = scores.groupby(["Horizon", "Model"], as_index=False).agg(
        MAE_pp=("absolute_error_pp", "mean"), Origins=("Origin", "nunique")
    )
    baseline = summary.loc[
        summary["Model"].eq("Model A (without consumption, with temperature)"),
        ["Horizon", "MAE_pp"],
    ].rename(columns={"MAE_pp": "Model A MAE_pp"})
    summary = summary.merge(baseline, on="Horizon", how="left", validate="many_to_one")
    summary["Change vs Model A (pp)"] = summary["MAE_pp"] - summary["Model A MAE_pp"]
    return summary.sort_values(
        ["Horizon", "Model"],
        key=lambda values: (
            values.map(
                {
                    "1-day": 0,
                    "7-day": 1,
                    "30-day": 2,
                    "60-day": 3,
                    "December 31": 4,
                    "February 8": 5,
                }
            )
            if values.name == "Horizon"
            else values
        ),
    )


def save_chart(results: pd.DataFrame) -> Path:
    """Plot drop-column MAE differences for both model specifications."""
    plot_data = results.copy()
    plot_data["label"] = (
        plot_data["Model"].str.replace("Regression ", "", regex=False)
        + " | "
        + plot_data["Variable removed"]
    )
    plot_data = plot_data.sort_values("Change in MAE (pp)")
    colors = [
        "#3274a1" if "without consumption" in model.lower() else "#c44e52"
        for model in plot_data["Model"]
    ]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(plot_data["label"], plot_data["Change in MAE (pp)"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_xlabel("Increase in one-day-ahead MAE when variable is removed (pp)")
    ax.set_title("Drop-column feature importance, rolling-origin test")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    output = HERE / "Gas_Storage_Feature_Importance_01.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    data = load_data()
    samples = build_samples(data)
    predictions = run_analysis(samples)
    overall, seasonal = summarize(predictions)
    chart_path = save_chart(overall)
    print(f"Test target dates: {predictions['target_date'].nunique()}")
    first_target = predictions["target_date"].min()
    last_target = predictions["target_date"].max()
    print(f"Test range: {first_target:%Y-%m-%d} to {last_target:%Y-%m-%d}")
    print("\nOverall drop-column results (MAE in pp):")
    print(overall.sort_values(["Model", "Importance rank"]).round(4).to_string(index=False))
    print("\nSeasonal drop-column results (MAE in pp):")
    print(
        seasonal.sort_values(["Model", "Season", "Importance rank"]).round(4).to_string(index=False)
    )
    horizon_results = rolling_horizon_analysis(samples, data)
    print("\nRecursive rolling-origin horizon results (storage-level MAE in pp):")
    print(horizon_results.round(4).to_string(index=False))
    temperature_results = temperature_importance_analysis(samples, data)
    print("\nMatched temperature experiment (MAE in pp):")
    print(temperature_results.round(4).to_string(index=False))
    print(f"\nChart saved to: {chart_path}")


if __name__ == "__main__":
    main()
