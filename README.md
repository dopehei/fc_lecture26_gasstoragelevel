# Gas Storage Level

Python package managed with [uv](https://docs.astral.sh/uv/).

## Setup

```sh
uv sync
```

## Checks

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
## Data retrieval

`gasstoragelevel.data_retrieval.fetch_gas_storage_levels()` downloads German gas storage
fill levels from the AGSI API into a pandas DataFrame with the columns `date`, `gas_year`
and `fill_level_pct`. Set the `AGSI_API_KEY` environment variable or put the key in the
root-level `.agsi_api_key` file, which is excluded by `.gitignore`. Credit GIE / AGSI as
the data source when publishing these data. See `gas_analytics.ipynb` for usage.

## Forecasting

The forecast section in `gas_analytics.ipynb` fits sktime's `SARIMAX` without exogenous
variables (SARIMA) to all available monthly mean fill levels. It plots the next two
months alongside the last 12 months of observations. Run the notebook from the
repository root so it can load `forecast_config.json`.

Configure the forecast in `forecast_config.json`:

- `algorithm`: registered forecaster name, initially `sarima`.
- `parameters`: keyword arguments passed to the sktime forecaster. `order` is
  `[p, d, q]`; `seasonal_order` is `[P, D, Q, s]`, where `s=12` means annual seasonality
  for monthly data. `trend` and `maxiter` control trend and optimizer iterations.
- `frequency`: pandas resampling frequency (`MS` means monthly averages labelled
  at the start of each month).
- `horizon_periods`: number of future periods to predict (`2` with `MS` = two months).
- `history_periods`: number of observed periods to display (`12` with `MS` = one year).
  This does not limit the training history.

The horizon starts after the last observed resampled period, not the current date.
First and last observed periods may be partial, matching the notebook's decomposition.
Missing periods and non-finite observations raise errors rather than being interpolated.
SARIMA requires at least two seasonal cycles. Estimates are not clipped to 0-100%;
fitting warnings remain visible, and forecasts are not guarantees.

```python
from gasstoragelevel.forecasting import forecast, load_forecast_config, plot_forecast

config = load_forecast_config("forecast_config.json")
series = df.set_index("date")["fill_level_pct"]
predictions = forecast(series, config)
ax = plot_forecast(series, predictions, config)
```

To add an algorithm selectable in JSON, register its sktime constructor in
`gasstoragelevel.forecasting.FORECASTERS`. For a one-off replacement, pass the
constructor as `forecast(series, config, forecaster_factory=YourForecaster)` and
set `parameters` to that algorithm's arguments. Both paths use the same preparation,
horizon, output validation, and plotting functions.
