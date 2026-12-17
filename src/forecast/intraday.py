"""Intraday update of the official day-ahead forecast.

At time t-h we know actual load up to t-h, so we also know how wrong the
official forecast has been in the last few hours. Those errors are
strongly correlated over time, so we can predict the error at t and
correct the official forecast for hour t.
"""
import pandas as pd


def intraday_features(df, h):
    y, f = df["load"], df["tso_forecast"]
    e = y - f
    local = df.index.tz_localize(None)
    X = pd.DataFrame(index=df.index)
    X["err_latest"] = e.shift(h)
    X["err_latest_1"] = e.shift(h + 1)
    X["err_latest_2"] = e.shift(h + 2)
    X["err_mean_6h"] = e.shift(h).rolling(6).mean()
    X["err_mean_24h"] = e.shift(h).rolling(24).mean()
    X["err_same_hour_yesterday"] = e.shift(max(24, h))
    X["official"] = f
    X["official_ramp"] = f - f.shift(h)
    X["load_latest"] = y.shift(h)
    X["hour"] = local.hour
    X["dow"] = local.dayofweek
    X["month"] = local.month
    return X, e
