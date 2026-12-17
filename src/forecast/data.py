"""Load the hourly Spanish electricity data and clean it."""
import os
import urllib.request

import pandas as pd


def load_energy(path, url=None, tz="Europe/Madrid"):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, path)
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(tz)
    df = df.set_index("time").sort_index()
    out = pd.DataFrame({
        "load": df["total load actual"],
        "tso_forecast": df["total load forecast"],
    })
    out = out[~out.index.duplicated()]
    return out


def clean(df):
    """Fill the few missing hours by time interpolation and report how many."""
    missing = int(df["load"].isna().sum())
    df = df.copy()
    df["load"] = df["load"].interpolate(method="time", limit=6)
    df["tso_forecast"] = df["tso_forecast"].interpolate(method="time", limit=6)
    return df.dropna(), missing
