import numpy as np
import pandas as pd

from src.forecast.features import check_no_leakage, issue_time, make_features
from src.forecast.intraday import intraday_features
from src.forecast.models import metrics, seasonal_naive


def toy(days=40):
    idx = pd.date_range("2017-01-01", periods=24 * days, freq="h", tz="Europe/Madrid")
    hours = idx.hour.to_numpy()
    load = 25000 + 5000 * np.sin(2 * np.pi * hours / 24) + np.arange(len(idx))
    return pd.DataFrame({"load": load, "tso_forecast": load + 100}, index=idx)


def test_issue_time_is_previous_day_at_issue_hour():
    df = toy()
    t = issue_time(df.index[[100]], 11)[0]
    target = df.index[100]
    assert t.date() == (target - pd.Timedelta(days=1)).date() and t.hour == 11


def test_features_never_look_past_issue_time():
    df = toy()
    X = make_features(df, 11)
    assert check_no_leakage(X, df, 11)
    # lag_168h must equal the load exactly one week earlier
    i = 24 * 10
    assert X["lag_168h"].iloc[i] == df["load"].iloc[i - 168]


def test_holiday_flag():
    df = toy()
    X = make_features(df, 11)
    jan6 = X.index.tz_localize(None).normalize() == pd.Timestamp("2017-01-06")
    assert X.loc[jan6, "is_holiday"].eq(1).all()  # Epiphany, national holiday in Spain


def test_intraday_uses_only_errors_known_h_hours_before():
    df = toy()
    df.iloc[50, 0] += 999  # one big surprise at hour 50
    X, e = intraday_features(df, h=3)
    assert X["err_latest"].iloc[53] == e.iloc[50]
    assert X["err_latest"].iloc[52] == e.iloc[49]


def test_metrics_and_naive():
    m = metrics([100, 200], [110, 180])
    assert round(m["MAPE_%"], 2) == 10.0 and m["MAE_MW"] == 15.0 and m["bias_MW"] == -5.0
    X = pd.DataFrame({"lag_168h": [1.0, 2.0]})
    assert list(seasonal_naive(X)) == [1.0, 2.0]
