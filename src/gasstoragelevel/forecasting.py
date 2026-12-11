"""Configurable sktime forecasts and history plots for gas storage levels."""

import json
from collections.abc import Callable
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator
from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.forecasting.sarimax import SARIMAX

FORECASTERS: dict[str, Callable[..., BaseForecaster]] = {"sarima": SARIMAX}


class ForecastConfig(BaseModel):
    """Intervals are relative to the final resampled observation."""

    model_config = ConfigDict(extra="forbid")

    algorithm: str = "sarima"
    parameters: dict[str, JsonValue] = Field(
        default_factory=lambda: {
            "order": [1, 1, 1],
            "seasonal_order": [1, 1, 1, 12],
            "trend": "n",
            "maxiter": 200,
        }
    )
    frequency: str = "MS"
    horizon_periods: int = Field(default=2, ge=1, strict=True)
    history_periods: int = Field(default=12, ge=1, strict=True)

    @field_validator("frequency")
    @classmethod
    def validate_frequency(cls, value: str) -> str:
        offset = pd.tseries.frequencies.to_offset(value)
        if offset.n <= 0:
            raise ValueError("frequency must be a positive pandas frequency.")
        return value


def load_forecast_config(path: str | Path = "forecast_config.json") -> ForecastConfig:
    """Read and validate a JSON configuration; file and parse errors propagate."""
    with Path(path).open(encoding="utf-8") as file:
        return ForecastConfig.model_validate(json.load(file))


def prepare_history(series: pd.Series, config: ForecastConfig) -> pd.Series:
    """Aggregate observations to regular means without filling missing periods."""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("History must have a DatetimeIndex.")
    if series.empty or series.index.hasnans or series.index.has_duplicates:
        raise ValueError("History must contain unique, non-missing dates and observations.")
    if (
        not pd.api.types.is_numeric_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
        or not np.isfinite(series.to_numpy(dtype=float)).all()
    ):
        raise ValueError("History must contain only finite numeric values.")
    history = series.sort_index().astype(float).resample(config.frequency).mean()
    if history.isna().any():
        raise ValueError("History contains periods without observations.")
    return history


def forecast(
    series: pd.Series,
    config: ForecastConfig,
    *,
    forecaster_factory: Callable[..., BaseForecaster] | None = None,
) -> pd.Series:
    """Fit on all history and predict future periods with a replaceable forecaster.

    Register a name in FORECASTERS for JSON selection, or pass a sktime-compatible
    constructor as forecaster_factory. Parameters are forwarded to that constructor.
    """
    history = prepare_history(series, config)
    factory = forecaster_factory
    if factory is None:
        if config.algorithm not in FORECASTERS:
            raise ValueError(f"Unknown forecast algorithm: {config.algorithm!r}.")
        factory = FORECASTERS[config.algorithm]
    model = factory(**config.parameters)
    if isinstance(model, SARIMAX):
        seasonal_period = model.get_params()["seasonal_order"][3]
        if seasonal_period > 1 and len(history) < 2 * seasonal_period:
            raise ValueError(
                f"SARIMA requires at least {2 * seasonal_period} observations "
                "at the configured frequency (two seasonal cycles)."
            )
    horizon = ForecastingHorizon(range(1, config.horizon_periods + 1), is_relative=True)
    model.fit(history)
    predictions = model.predict(fh=horizon)
    if not isinstance(predictions, pd.Series) or not np.isfinite(predictions).all():
        raise ValueError("The forecast algorithm returned invalid predictions.")
    expected_index = pd.date_range(
        start=history.index[-1], periods=config.horizon_periods + 1, freq=config.frequency
    )[1:]
    if not predictions.index.equals(expected_index):
        raise ValueError("The forecast algorithm returned an unexpected forecast horizon.")
    return predictions.rename("forecast")


def plot_forecast(
    series: pd.Series,
    predictions: pd.Series,
    config: ForecastConfig,
) -> Axes:
    """Plot recent history and forecast with the y-axis starting at zero."""
    history = prepare_history(series, config).iloc[-config.history_periods :]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(history.index, history, label="Observed mean", color="#1f77b4", linewidth=1.8)
    connected_forecast = pd.concat([history.iloc[-1:], predictions])
    ax.plot(
        connected_forecast.index,
        connected_forecast,
        label=f"{config.algorithm.upper()} forecast",
        color="#d62728",
        linestyle="--",
        marker="o",
    )
    ax.axvline(history.index[-1], color="gray", alpha=0.5, linestyle=":")
    ax.set_title("German gas storage fill level: history and forecast", loc="left")
    ax.set_xlabel("Date")
    ax.set_ylabel("Fill level (%)")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.text(0.99, 0.01, "Source: Bundesnetzagentur / AGSI+", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return ax
