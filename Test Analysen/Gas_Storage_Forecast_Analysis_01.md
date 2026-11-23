# German Gas Storage Forecast Analysis

*Results documented from the executed `gas_storage_forecast.ipynb`; forecasts are reproduced from its saved outputs and have not been recalculated.*

## 1. Current Forecast Results

The latest date with an observed storage level and all model inputs is **November 13, 2026**, with storage at **57.45%**. The forecast values below are predictions, not observed outcomes.

| Target date | Initial level on Nov 13, 2026 | Regression without consumption | Regression with consumption | Previous-winter benchmark |
|---|---:|---:|---:|---:|
| December 31, 2026 | 57.45% | 47.51% | 46.57% | 39.32% |
| February 8, 2027 | 57.45% | 28.66% | 25.83% | 9.61% |

## 2. Previous-Winter Benchmark – Methodology

For each target, the benchmark adds the storage-level change from the equivalent period of the previous winter to the current starting level. The change is signed and measured in percentage points (percentage points, or pp):

`benchmark = current starting level + (previous-winter target level - previous-winter starting level)`

Example for December 31: observed storage was **74.72%** on November 13, 2025, and **56.59%** on December 31, 2025. The observed change was **−18.13 pp**. Applied to the observed November 13, 2026 starting level, the benchmark is **57.45% − 18.13 pp = 39.32%**. The historical levels in this example are observations; 39.32% is a forecast benchmark.

## 3. Historical Forecast Accuracy

Mean absolute error (MAE) is reported in percentage points. Lower is better.

| Approach | December 31 MAE (pp) | February 8 MAE (pp) |
|---|---:|---:|
| Previous-winter benchmark | 3.33 | 7.56 |
| Regression without consumption | 6.29 | 19.00 |
| Regression with consumption | 5.47 | 14.60 |

Backtests started on November 13 in 2023, 2024, and 2025, with targets on December 31 and the following February 8. Each regression was fitted using only training targets observable by its start date, then forecast recursively. For each backtest, the benchmark used the previous winter’s change between equivalent calendar dates. Predicted and observed target levels were compared for each winter; MAE is the average of the three absolute errors for each horizon and method.

## 4. Estimation of Future Explanatory Variables

Temperature, total gas consumption, total imports, and total exports use the same estimation procedure. For each future calendar day, the seasonal component is the median of observed values available by the forecast start and within 14 calendar days of that target date; the year boundary is treated cyclically. The recent component is the median of the latest 14 available daily levels. The estimate weights these **75% seasonal and 25% recent**. As the forecast advances, each estimated input is appended to the recent series, so later estimates can incorporate earlier estimated levels. No separate trend extrapolation or external weather, demand, import, or export forecast is used.

## 5. Brief Interpretation

Across the three historical winter tests, the previous-winter benchmark had the lowest MAE for both horizons: 3.33 pp for December 31 and 7.56 pp for February 8. Including gas consumption improved the regression compared with the version without consumption, reducing MAE from 6.29 to 5.47 pp in December and from 19.00 to 14.60 pp in February; it did not outperform the benchmark. The current forecasts start from an observed 57.45% on November 13, 2026. The methods diverge materially by February, from 9.61% for the benchmark to 25.83% for the consumption regression. These results should be treated as scenarios, not precise point predictions: the backtest covers only three winters, future explanatory variables are estimated from historical seasonal and recent levels, and recursive input and storage errors can accumulate over the longer February horizon.

## Further Analysis – 1. Feature Importance Analysis

### 1.1 Research Motivation and Question

The forecasting models use several explanatory variables to predict daily changes in German gas storage. Their additional predictive contributions, conditional on the previous day's storage level, are not known. This analysis ranks temperature, gas consumption, imports, exports, and annual seasonality while retaining previous-day storage as a control in every regression.

**Research question:** “Which explanatory variables have the greatest additional predictive importance for daily changes in German gas storage levels, after controlling for the previous day's storage level?”

### 1.2 Methodology

Drop-column importance was evaluated using the existing standardized linear-regression framework and the next-day storage change as the target. For each variable group, the model was refitted after removing that group. Feature importance is the MAE without the group minus the full-model MAE, in percentage points (pp); positive values mean removal worsened accuracy, while negative values mean it improved accuracy. Sine and cosine seasonality were removed together. Previous-day storage remained in every full and reduced model.

Evaluation used a rolling-origin, expanding-window test: 680 consecutive next-day targets from **January 2, 2025, through November 13, 2026**. For each forecast date, models and standardization parameters were fitted only on complete observations whose next-day outcomes were available by that date. Model A excludes consumption; Model B includes it. Both use the same complete-case dates for comparability. Seasonal summaries classify target dates in November–March as winter and April–October as summer (253 winter and 427 summer targets).

### 1.3 Results

Overall one-day-ahead results are reported below. Ranks are within each model, from the largest to the smallest MAE increase after removal.

| Model | Explanatory variable removed | Full-model MAE (pp) | MAE without variable (pp) | Change in MAE (pp) | Rank |
|---|---|---:|---:|---:|---:|
| A: without consumption | Gas exports | 0.1506 | 0.1852 | 0.0345 | 1 |
| A: without consumption | Gas imports | 0.1506 | 0.1823 | 0.0317 | 2 |
| A: without consumption | Temperature | 0.1506 | 0.1646 | 0.0140 | 3 |
| A: without consumption | Annual seasonality (sin + cos) | 0.1506 | 0.1552 | 0.0046 | 4 |
| B: with consumption | Gas consumption | 0.1008 | 0.1506 | 0.0498 | 1 |
| B: with consumption | Gas imports | 0.1008 | 0.1351 | 0.0343 | 2 |
| B: with consumption | Gas exports | 0.1008 | 0.1178 | 0.0170 | 3 |
| B: with consumption | Annual seasonality (sin + cos) | 0.1008 | 0.1021 | 0.0013 | 4 |
| B: with consumption | Temperature | 0.1008 | 0.1004 | -0.0004 | 5 |

The seasonal comparison shows the change in MAE (pp) when each variable group is removed; positive values indicate improved accuracy from retaining the group.

| Model | Variable removed | Winter (Nov–Mar) | Summer (Apr–Oct) |
|---|---|---:|---:|
| A: without consumption | Temperature | 0.0763 | -0.0230 |
| A: without consumption | Gas consumption | Not included | Not included |
| A: without consumption | Gas imports | 0.0811 | 0.0024 |
| A: without consumption | Gas exports | 0.0631 | 0.0176 |
| A: without consumption | Annual seasonality (sin + cos) | -0.0025 | 0.0088 |
| B: with consumption | Temperature | 0.0007 | -0.0011 |
| B: with consumption | Gas consumption | 0.0390 | 0.0562 |
| B: with consumption | Gas imports | 0.0572 | 0.0207 |
| B: with consumption | Gas exports | 0.0227 | 0.0137 |
| B: with consumption | Annual seasonality (sin + cos) | 0.0027 | 0.0004 |

![Horizontal ranking of drop-column feature importance for Models A and B](Gas_Storage_Feature_Importance_01.png)

### 1.4 Interpretation

In Model B, gas consumption has the greatest overall additional predictive importance: removing it raises MAE by 0.0498 pp. Imports are next (0.0343 pp), followed by exports (0.0170 pp). Temperature is useful in Model A (0.0140 pp), but its removal slightly lowers Model B MAE (-0.0004 pp), indicating negligible additional contribution once consumption is present. Comparing the full models, adding consumption lowers one-day MAE from 0.1506 to 0.1008 pp. Annual seasonality contributes relatively little overall (0.0046 pp in A and 0.0013 pp in B). Seasonal results vary: in winter Model A benefits from temperature and imports, while in summer temperature removal improves its MAE. These are predictive associations, not causal effects.

### 1.5 Implications for Future Forecasting

Consumption and imports merit attention in short-horizon model development; winter temperature and imports also matter in Model A. The existing with-consumption recursive forecasts are 46.57% for December 31, 2026, and 25.83% for February 8, 2027, versus 47.51% and 28.66% without consumption. The one-day accuracy gain supports retaining consumption as a model-based scenario, but does not establish that it improves these long-horizon forecasts: future consumption and other inputs must be estimated, and their errors can accumulate recursively. The feature analysis covers one rolling test period, while the separate winter backtest covers only three winters, limiting generalization.

### 1.6 Relative Magnitude of One-Day-Ahead Importance

The relative change is calculated as `100 × (MAE without variable − full-model MAE) / full-model MAE`. Positive values indicate that removing the variable worsens one-day-ahead accuracy; negative values indicate an improvement after removal.

| Model | Variable removed | Full-model MAE (pp) | MAE without variable (pp) | Increase in MAE (pp) | Relative increase (%) |
|---|---|---:|---:|---:|---:|
| A: without consumption | Gas exports | 0.1506 | 0.1852 | 0.0345 | 22.93 |
| A: without consumption | Gas imports | 0.1506 | 0.1823 | 0.0317 | 21.03 |
| A: without consumption | Temperature | 0.1506 | 0.1646 | 0.0140 | 9.27 |
| A: without consumption | Annual seasonality (sin + cos) | 0.1506 | 0.1552 | 0.0046 | 3.07 |
| B: with consumption | Gas consumption | 0.1008 | 0.1506 | 0.0498 | 49.42 |
| B: with consumption | Gas imports | 0.1008 | 0.1351 | 0.0343 | 34.00 |
| B: with consumption | Gas exports | 0.1008 | 0.1178 | 0.0170 | 16.90 |
| B: with consumption | Annual seasonality (sin + cos) | 0.1008 | 0.1021 | 0.0013 | 1.25 |
| B: with consumption | Temperature | 0.1008 | 0.1004 | -0.0004 | -0.41 |

### 1.7 Recursive Forecast-Horizon Comparison

To test whether one-day importance carries to longer horizons, full and reduced models were backtested from November 13, 2023, 2024, and 2025. At each origin, each regression was fitted only on outcomes available by that date. Storage was then forecast recursively; future temperature, consumption, imports, and exports were estimated using the notebook's 75% seasonal median (observations available at the origin within ±14 calendar days, cyclic across year-end) and 25% recent 14-day median. Estimated future inputs were rolled forward, while observed future storage was reserved for scoring only.

The values below are MAE of the **forecast storage level** at the horizon, measured in percentage points. Each reduced-model cell shows `MAE (change from full model)`. Changes are calculated directly from the forecast errors, not by multiplying one-day MAE differences by the number of days. Each horizon's MAE averages the three historical origins.

**Model A: without gas consumption**

| Horizon | Full MAE (pp) | Without temperature: MAE (Δ pp) | Without imports: MAE (Δ pp) | Without exports: MAE (Δ pp) | Without seasonality: MAE (Δ pp) |
|---|---:|---:|---:|---:|---:|
| 7 days | 0.9298 | 0.9526 (+0.0228) | 0.6695 (-0.2602) | 0.4540 (-0.4758) | 1.0861 (+0.1564) |
| 30 days | 5.3321 | 6.4085 (+1.0763) | 1.4753 (-3.8569) | 2.3474 (-2.9847) | 5.6461 (+0.3140) |
| 60 days | 11.9382 | 10.8584 (-1.0798) | 5.2404 (-6.6978) | 6.7810 (-5.1572) | 13.1188 (+1.1806) |
| December 31 | 6.2933 | 6.2340 (-0.0593) | 2.6821 (-3.6111) | 1.3094 (-4.9839) | 7.1836 (+0.8904) |
| February 8 | 19.0060 | 18.1357 (-0.8704) | 14.1243 (-4.8818) | 17.1522 (-1.8539) | 19.7500 (+0.7440) |

**Model B: with gas consumption**

| Horizon | Full MAE (pp) | Without temperature: MAE (Δ pp) | Without consumption: MAE (Δ pp) | Without imports: MAE (Δ pp) | Without exports: MAE (Δ pp) | Without seasonality: MAE (Δ pp) |
|---|---:|---:|---:|---:|---:|---:|
| 7 days | 0.9174 | 0.9185 (+0.0011) | 0.9298 (+0.0124) | 0.7362 (-0.1812) | 0.5776 (-0.3398) | 0.9525 (+0.0351) |
| 30 days | 4.3333 | 4.3376 (+0.0043) | 5.3321 (+0.9988) | 1.3273 (-3.0060) | 2.0492 (-2.2841) | 4.3740 (+0.0407) |
| 60 days | 11.2477 | 11.1450 (-0.1028) | 11.9382 (+0.6905) | 6.6265 (-4.6212) | 7.6964 (-3.5513) | 11.6561 (+0.4084) |
| December 31 | 5.4694 | 5.4182 (-0.0512) | 6.2933 (+0.8238) | 3.4315 (-2.0379) | 2.5064 (-2.9630) | 5.7277 (+0.2583) |
| February 8 | 14.6047 | 14.3199 (-0.2849) | 19.0060 (+4.4013) | 12.5570 (-2.0477) | 13.0766 (-1.5282) | 14.9800 (+0.3752) |

### 1.8 Interpretation Across Horizons

One-day importance does not transfer uniformly to recursive horizons. Consumption provides little benefit at 7 days in Model B (+0.0124 pp when removed), but its removal raises MAE by 0.9988 pp at 30 days, 0.6905 pp at 60 days, 0.8238 pp on December 31, and 4.4013 pp on February 8. This makes consumption particularly useful in the longer tested horizons. In contrast, although imports and exports improve one-day predictions, removing either lowers recursive MAE at every reported horizon in both models; the gains are especially large at 30 and 60 days. Temperature and annual seasonality have small or mixed recursive effects. These results suggest that the forecast value of an input depends on horizon and on the accuracy of its future estimates. They are predictive comparisons, not evidence of causal effects.

### 1.9 Temperature Importance Without Gas Consumption

**Research question:** Does temperature become more important for predicting German gas storage when gas consumption is excluded?

**Methodology.** Model A includes previous-day storage (control), temperature, imports, exports, and annual sine/cosine seasonality. Model C removes only temperature from Model A; it therefore excludes both temperature and consumption. Model B includes temperature and consumption. Models A, C, and B are compared on the same 680 one-day-ahead rolling-origin test dates. Recursive comparisons use the same November 13 origins in 2023, 2024, and 2025, the same future-input estimator described in Section 1.7, and the same target dates. All fitting uses outcomes available by each origin; future observed storage is used only to score forecasts. The table reports forecast-level MAE in pp. The change is `MAE without temperature − MAE with temperature`; relative change is calculated against the corresponding model with temperature. Positive values mean temperature improves accuracy.

| Horizon | Model A with temperature MAE (pp) | Model C without temperature MAE (pp) | A-to-C change (pp) | Relative change (%) | Model B with temperature and consumption MAE (pp) | Model B without temperature MAE (pp) | B temperature-removal change (pp) | Relative change (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-day | 0.1506 | 0.1646 | +0.0140 | +9.30% | 0.1008 | 0.1004 | -0.0004 | -0.40% |
| 7-day | 0.9298 | 0.9526 | +0.0228 | +2.45% | 0.9174 | 0.9185 | +0.0011 | +0.12% |
| 30-day | 5.3321 | 6.4085 | +1.0763 | +20.19% | 4.3333 | 4.3376 | +0.0043 | +0.10% |
| 60-day | 11.9382 | 10.8584 | -1.0798 | -9.05% | 11.2477 | 11.1450 | -0.1028 | -0.91% |
| December 31 | 6.2933 | 6.2340 | -0.0593 | -0.94% | 5.4694 | 5.4182 | -0.0512 | -0.94% |
| February 8 | 19.0060 | 18.1357 | -0.8704 | -4.58% | 14.6047 | 14.3199 | -0.2849 | -1.95% |

The one-day test uses 680 matched forecast dates. Each recursive horizon uses three matched November 13 origins. The 60-day and fixed-date scores are calculated from predicted versus observed storage levels at those targets, not by scaling daily errors.

**Interpretation.** Without consumption, temperature improves one-day, 7-day, and 30-day accuracy, with the largest effect at 30 days (+1.0763 pp, or 20.19%). Its contribution is not stable at longer horizons: removing temperature improves Model A's MAE by 1.0798 pp at 60 days and by 0.0593 and 0.8704 pp at December 31 and February 8, respectively. With consumption included, temperature removal has near-zero or slightly negative effects across all horizons (from +0.0043 pp at 30 days to -0.2849 pp on February 8). Thus consumption appears to capture predictive information that overlaps with temperature in this setup; temperature's additional predictive contribution is larger in Model A for shorter horizons, but not consistently over longer recursive forecasts. These are predictive associations, not causal effects: a small incremental MAE contribution does not imply that temperature has no physical influence on gas demand or storage.
