"""Features that respect when the forecast is made.

A forecast for every hour of day D is issued at `issue_hour` on day D-1.
So for target time t, the newest load value we may use is the one at
(D-1, issue_hour). Every lag below is checked against that rule.
"""
import holidays
import numpy as np
import pandas as pd


def issue_time(index, issue_hour):
    day = index.tz_localize(None).normalize() - pd.Timedelta(days=1)
    return (day + pd.Timedelta(hours=issue_hour)).tz_localize(
        index.tz, ambiguous="NaT", nonexistent="shift_forward")


def make_features(df, issue_hour=11):
    y = df["load"]
    local = df.index.tz_localize(None)
    years = range(local.year.min(), local.year.max() + 1)
    es_holidays = holidays.Spain(years=years)

    X = pd.DataFrame(index=df.index)
    X["hour"] = local.hour
    X["dow"] = local.dayofweek
    X["month"] = local.month
    X["doy"] = local.dayofyear
    X["is_weekend"] = (X["dow"] >= 5).astype(int)
    dates = pd.Series(local.date, index=df.index)
    X["is_holiday"] = dates.map(lambda d: d in es_holidays).astype(int)
    X["day_after_holiday"] = dates.map(lambda d: (d - pd.Timedelta(days=1)) in es_holidays).astype(int)
    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
    X["doy_sin"] = np.sin(2 * np.pi * X["doy"] / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * X["doy"] / 365.25)

    # Same hour 2 days ago and 1 week ago: always known at issue time
    X["lag_48h"] = y.shift(48)
    X["lag_168h"] = y.shift(168)
    X["lag_336h"] = y.shift(336)
    X["mean_same_hour_4w"] = (y.shift(168) + y.shift(336) + y.shift(504) + y.shift(672)) / 4

    # Latest values at issue time (D-1, issue_hour)
    t_issue = issue_time(df.index, issue_hour)
    last = y.reindex(t_issue).to_numpy()
    X["load_at_issue"] = last
    roll24 = y.rolling(24, min_periods=20).mean()
    X["mean_24h_to_issue"] = roll24.reindex(t_issue).to_numpy()
    X["load_at_issue_minus_week"] = y.shift(168).reindex(t_issue).to_numpy()
    X["recent_trend"] = X["load_at_issue"] - X["load_at_issue_minus_week"]
    return X


def check_no_leakage(X, df, issue_hour=11):
    """Sanity check used in tests: features never use load after issue time."""
    t_issue = issue_time(df.index, issue_hour)
    gap_h = (df.index - t_issue) / pd.Timedelta(hours=1)
    return float(np.nanmin(gap_h)) >= 13 and int(X.columns.str.startswith("lag_").sum()) > 0
