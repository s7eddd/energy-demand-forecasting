"""Baselines and machine learning models."""
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def seasonal_naive(X, lag="lag_168h"):
    return X[lag].to_numpy()


def ridge_model():
    cat = ["hour", "dow", "month"]
    num = ["is_weekend", "is_holiday", "day_after_holiday", "hour_sin", "hour_cos",
           "doy_sin", "doy_cos", "lag_48h", "lag_168h", "lag_336h", "mean_same_hour_4w",
           "load_at_issue", "mean_24h_to_issue", "recent_trend"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0)), cat + num


def lgbm(params, objective="regression", alpha=None, seed=42):
    kw = dict(params, objective=objective, random_state=seed, verbose=-1, n_jobs=2)
    if alpha is not None:
        kw["alpha"] = alpha
    return lgb.LGBMRegressor(**kw)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    err = p - y
    return {
        "MAPE_%": float(np.mean(np.abs(err) / y) * 100),
        "MAE_MW": float(np.mean(np.abs(err))),
        "RMSE_MW": float(np.sqrt(np.mean(err ** 2))),
        "bias_MW": float(np.mean(err)),
    }
