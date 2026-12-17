# Electricity Demand Forecasting: Day-Ahead and Intraday

![tests](https://github.com/s7eddd/energy-demand-forecasting/actions/workflows/ci.yml/badge.svg)

Forecasting hourly national electricity demand for Spain (2015 to 2018) and comparing every model against the grid operator's own published forecast, the benchmark that actually matters.

**Main result:** updating the official forecast with the latest actual demand cuts the error by **55% one hour ahead**, **37% two hours ahead** and **25% three hours ahead**, on a full untouched test year (8,760 hours of 2018).

The day-ahead part has an honest result too. Without weather data, my best model is 41% better than a naive baseline, but it is still far behind the operator's forecast, which uses weather forecasts. The project measures exactly how big that gap is.

## Why this matters

Utilities and grid operators (Kahramaa in Qatar, for example) plan generation, buy power and balance the grid from hourly demand forecasts. Every MW of forecast error costs money through reserves and balancing. A forecast that improves during the day, as new meter data arrives, has direct value.

## Data

The [ENTSO-E / REE dataset for Spain](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather), downloaded automatically from the [darts](https://github.com/unit8co/darts) repository. It has **35,064 hourly values** of actual national demand plus the operator's day-ahead forecast for each hour. 36 missing hours were filled by time interpolation.

**Split by time:** 2015 to 2016 for training, 2017 for validation and model choice, 2018 as the test year, used once. For the 2018 results, the models were retrained on 2015 to 2017.

## Part 1: Day-ahead forecast

**Setup:** the forecast for every hour of day D is made at **11:00 on day D-1**, which is when day-ahead power markets close. Every feature only uses data available at that moment, and a unit test checks this (`check_no_leakage`). The features are calendar and Spanish public holidays, the load at the same hour 2 days, 1 week and 2 weeks back, the 4 week same hour average, and the latest load at issue time.

| Model (test year 2018) | MAPE | MAE (MW) |
|---|---|---|
| Seasonal naive (same hour last week) | 9.12% | 2,643 |
| Ridge regression | 6.87% | 1,995 |
| **LightGBM, my features only** | **5.40%** | 1,581 |
| Hybrid LightGBM (my features + official forecast) | 1.03% | 302 |
| **Official operator forecast** | **0.93%** | 270 |

```mermaid
xychart-beta
    title "Day-ahead error, test year 2018 (MAPE %)"
    x-axis ["Naive", "Ridge", "LightGBM", "Hybrid", "Official"]
    y-axis "MAPE %" 0 --> 10
    bar [9.12, 6.87, 5.40, 1.03, 0.93]
```

**What I learned:**
* LightGBM cut the naive error by 41%. The most useful features were hour of day, the 4 week same hour average and the latest load at issue time.
* The operator's forecast is about 6x more accurate, because demand depends heavily on temperature and they use weather forecasts. **Weather data is worth more than any model choice here.**
* Feeding the official forecast into my model (hybrid) did not beat it (1.03% vs 0.93%). Trying to second-guess a strong forecast a day ahead, without new information, added noise.

So I asked a different question: when *does* new information arrive?

## Part 2: Intraday update (main result)

During the day, actual demand arrives every hour. The official forecast's errors are strongly correlated over time: if it was 500 MW too low at 09:00, it is probably too low at 10:00 too. So `h` hours before each target hour I predict the official forecast's error and correct it.

Inputs are the official forecast's last 3 errors, its 6h and 24h average error, its error at the same hour yesterday, the latest actual load, the official forecast ramp and the calendar. The model is LightGBM trained on the error. I compared it with simply adding the latest error.

| Hours ahead | Official forecast | + latest error | **+ ML correction** | Error change |
|---|---|---|---|---|
| 1 | 0.93% | 0.45% | **0.42%** | **-55%** |
| 2 | 0.93% | 0.67% | **0.58%** | **-37%** |
| 3 | 0.93% | 0.81% | **0.69%** | **-25%** |
| 6 | 0.93% | 1.09% (worse) | **0.84%** | **-9%** |
| 12 | 0.93% | 1.29% (worse) | **0.92%** | -1% |

*MAPE on the 2018 test year. Validation on 2017 gave the same pattern (-58%, -40%, -29%, -11%, -2%).*

```mermaid
xychart-beta
    title "Intraday error by hours ahead, 2018 (MAPE %)"
    x-axis "Hours ahead" [1, 2, 3, 6, 12]
    y-axis "MAPE %" 0 --> 1.4
    line [0.93, 0.93, 0.93, 0.93, 0.93]
    line [0.45, 0.67, 0.81, 1.09, 1.29]
    line [0.42, 0.58, 0.69, 0.84, 0.92]
```
*Flat line: official forecast. Rising line: just adding the latest error. Lowest line: ML correction.*

**Takeaways:**
* The gain is large close to real time and fades by about 12 hours ahead, which is when the latest error stops carrying information.
* Simply adding the latest error works one hour ahead but is already **worse than doing nothing** 6 hours ahead. The ML model learns how quickly the error fades, so it never does worse than the official forecast.
* **Uncertainty:** the 1 hour ahead model also gives an 80% prediction interval (LightGBM quantile regression). 80.0% of actual values fell inside it on the 2018 test year, with an average width of 377 MW.

## Project structure

```
src/forecast/
  data.py       load and clean the hourly data (timezone aware)
  features.py   day-ahead features with a strict "known at 11:00 on D-1" rule
  intraday.py   features for updating the official forecast h hours ahead
  models.py     seasonal naive, ridge, LightGBM, metrics
pipeline.py     runs everything and writes reports/
tests/          5 unit tests incl. leakage and holiday checks (GitHub Actions)
reports/        model_comparison.csv, intraday_comparison.csv, monthly and hourly errors,
                feature_importance.csv, metrics.json
```

## Run it

```bash
pip install -r requirements.txt
python pipeline.py     # about 25 seconds on a laptop
pytest -q
```

## What I'd do next

* Add weather forecasts (temperature for the 5 largest cities) to the day-ahead model, which should close most of the gap
* Probabilistic day-ahead forecasts with conformal intervals
* Apply the intraday updater to a utility's own data, where it can run every hour on new meter readings
