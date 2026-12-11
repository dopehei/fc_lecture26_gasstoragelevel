import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sktime.forecasting.naive import NaiveForecaster

from gasstoragelevel.forecasting import (
    FORECASTERS,
    ForecastConfig,
    forecast,
    load_forecast_config,
    plot_forecast,
    prepare_history,
)


@pytest.fixture
def history() -> pd.Series:
    rng = np.random.default_rng(42)
    time = np.arange(72)
    return pd.Series(
        60 + 20 * np.sin(2 * np.pi * time / 12) + rng.normal(0, 0.8, len(time)),
        index=pd.date_range("2020-01-01", periods=len(time), freq="MS"),
        name="fill_level_pct",
    )


def test_sarima_forecasts_next_two_months_and_plots_last_year(history: pd.Series) -> None:
    config = ForecastConfig()
    predictions = forecast(history, config)

    pd.testing.assert_index_equal(
        predictions.index, pd.date_range("2026-01-01", periods=2, freq="MS")
    )
    assert np.isfinite(predictions).all()
    ax = plot_forecast(history, predictions, config)
    try:
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), history.iloc[-12:])
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), history.index[-12:].to_numpy())
        np.testing.assert_array_equal(ax.lines[1].get_ydata()[1:], predictions)
        ax.figure.canvas.draw()
        assert ax.get_ylim()[0] == 0
    finally:
        plt.close(ax.figure)


def test_replacement_forecaster_uses_configured_intervals_and_all_history(
    history: pd.Series, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(FORECASTERS, "mean", NaiveForecaster)
    config = ForecastConfig(
        algorithm="mean", parameters={"strategy": "mean"}, horizon_periods=3, history_periods=2
    )
    predictions = forecast(history.iloc[::-1], config)
    assert len(predictions) == 3
    np.testing.assert_allclose(predictions, history.mean())

    quarterly = config.model_copy(update={"frequency": "QS"})
    explicit = forecast(history, quarterly, forecaster_factory=NaiveForecaster)
    pd.testing.assert_index_equal(explicit.index, pd.date_range("2026-01-01", periods=3, freq="QS"))
    np.testing.assert_allclose(explicit, history.resample("QS").mean().mean())


def test_daily_history_is_aggregated_to_monthly_means() -> None:
    series = pd.Series(
        [10.0, 20.0, 30.0],
        index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-01"]),
    )
    prepared = prepare_history(series, ForecastConfig())
    np.testing.assert_allclose(prepared, [15.0, 30.0])


@pytest.mark.parametrize(
    "settings",
    [
        {"horizon_periods": 0},
        {"horizon_periods": 1.5},
        {"history_periods": -1},
        {"frequency": "not-a-frequency"},
        {"frequency": "0MS"},
        {"horizons": 2},
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, settings: dict) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValidationError):
        load_forecast_config(path)


@pytest.mark.parametrize("invalid", ["gap", "nan", "infinity", "duplicate", "empty", "index"])
def test_invalid_history_is_rejected(history: pd.Series, invalid: str) -> None:
    if invalid == "gap":
        history = history.drop(history.index[20])
    elif invalid == "nan":
        history.iloc[20] = np.nan
    elif invalid == "infinity":
        history.iloc[20] = np.inf
    elif invalid == "duplicate":
        history = pd.concat([history, history.iloc[-1:]])
    elif invalid == "empty":
        history = history.iloc[:0]
    else:
        history = history.reset_index(drop=True)
    with pytest.raises(ValueError, match="History"):
        forecast(history, ForecastConfig())


def test_insufficient_seasonal_history_is_rejected(history: pd.Series) -> None:
    with pytest.raises(ValueError, match="at least 24"):
        forecast(history.iloc[:23], ForecastConfig())


def test_unknown_algorithm_is_rejected(history: pd.Series) -> None:
    with pytest.raises(ValueError, match="Unknown forecast algorithm"):
        forecast(history, ForecastConfig(algorithm="unknown"))
