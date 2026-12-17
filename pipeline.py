"""Train, validate on 2017, test on 2018 and write reports."""
import json

import numpy as np
import pandas as pd
import yaml

from src.forecast.data import clean, load_energy
from src.forecast.features import make_features
from src.forecast.intraday import intraday_features
from src.forecast.models import lgbm, metrics, ridge_model, seasonal_naive


def split(df, X, cfg):
    d = df.index.tz_localize(None)
    tr = d <= pd.Timestamp(cfg["split"]["train_end"]) + pd.Timedelta(hours=23)
    va = (d > pd.Timestamp(cfg["split"]["train_end"]) + pd.Timedelta(hours=23)) & \
         (d <= pd.Timestamp(cfg["split"]["valid_end"]) + pd.Timedelta(hours=23))
    te = d > pd.Timestamp(cfg["split"]["valid_end"]) + pd.Timedelta(hours=23)
    return tr, va, te


def fit_predict(train_X, train_y, test_X, cfg, feats, feats_h):
    out = {}
    out["Seasonal naive (same hour last week)"] = seasonal_naive(test_X)
    ridge, rcols = ridge_model()
    ridge.fit(train_X[rcols], train_y)
    out["Ridge regression"] = ridge.predict(test_X[rcols])
    m = lgbm(cfg["lightgbm"]).fit(train_X[feats], train_y)
    out["LightGBM (own features only)"] = m.predict(test_X[feats])
    h = lgbm(cfg["lightgbm"]).fit(train_X[feats_h], train_y)
    out["Hybrid LightGBM (+ official forecast)"] = h.predict(test_X[feats_h])
    out["Official TSO forecast"] = test_X["tso_forecast"].to_numpy()
    return out, m, h


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    raw = load_energy(cfg["data"]["path"], cfg["data"]["url"], cfg["data"]["timezone"])
    df, missing = clean(raw)
    X = make_features(df, cfg["forecast"]["issue_hour"])
    X["tso_forecast"] = df["tso_forecast"]
    # the official forecast's own recent error, known at issue time
    tso_err = (df["tso_forecast"] - df["load"])
    X["tso_error_at_issue_7d"] = tso_err.rolling(168, min_periods=100).mean().shift(13)
    y = df["load"]
    ok = X.notna().all(axis=1)
    X, y, df = X[ok], y[ok], df[ok]
    tr, va, te = split(df, X, cfg)
    print(f"hours: train {tr.sum()}, valid {va.sum()}, test {te.sum()}; missing filled {missing}")

    feats = [c for c in X.columns if c not in ("tso_forecast", "tso_error_at_issue_7d")]
    feats_h = feats + ["tso_forecast", "tso_error_at_issue_7d"]

    rows = []
    # 1. Validation: train 2015-2016, score 2017
    preds_va, _, _ = fit_predict(X[tr], y[tr], X[va], cfg, feats, feats_h)
    for k, p in preds_va.items():
        rows.append({"split": "valid 2017", "model": k, **metrics(y[va], p)})
    # 2. Test: retrain on 2015-2017, score 2018 once
    trva = tr | va
    preds_te, m_own, m_h = fit_predict(X[trva], y[trva], X[te], cfg, feats, feats_h)
    for k, p in preds_te.items():
        rows.append({"split": "test 2018", "model": k, **metrics(y[te], p)})
    res = pd.DataFrame(rows).round(3)
    res.to_csv("reports/model_comparison.csv", index=False)
    print(res.to_string(index=False))

    yt = y[te]
    hyb = preds_te["Hybrid LightGBM (+ official forecast)"]
    own = preds_te["LightGBM (own features only)"]
    tso = preds_te["Official TSO forecast"]

    q_lo, q_hi = cfg["forecast"]["quantiles"]

    # 3. Breakdowns on the test year
    local = yt.index.tz_localize(None)
    frame = pd.DataFrame({"actual": yt.to_numpy(), "tso": tso, "own": own, "hybrid": hyb},
                         index=local)
    ape = lambda c: (frame[c] - frame["actual"]).abs() / frame["actual"] * 100
    monthly = pd.DataFrame({
        "month": frame.index.month,
        "tso": ape("tso"), "own": ape("own"), "hybrid": ape("hybrid"),
    }).groupby("month").mean().round(3)
    monthly.to_csv("reports/monthly_mape_2018.csv")
    hourly = pd.DataFrame({"hour": frame.index.hour, "tso": ape("tso"), "hybrid": ape("hybrid")}) \
        .groupby("hour").mean().round(3)
    hourly.to_csv("reports/hourly_mape_2018.csv")
    peak = frame["actual"] >= frame["actual"].quantile(0.9)
    peak_mape = {c: float(ape(c)[peak].mean()) for c in ["tso", "own", "hybrid"]}

    imp = pd.Series(m_own.booster_.feature_importance("gain"), index=feats)
    imp = (imp / imp.sum()).sort_values(ascending=False).round(4)
    imp.rename("gain_share").to_csv("reports/feature_importance.csv")


    test = res[res.split == "test 2018"].set_index("model")
    tso_mape = test.loc["Official TSO forecast", "MAPE_%"]
    hyb_mape = test.loc["Hybrid LightGBM (+ official forecast)", "MAPE_%"]
    summary = {
        "test_hours": int(te.sum()),
        "missing_hours_filled": missing,
        "test_mape": test["MAPE_%"].to_dict(),
        "hybrid_vs_tso_error_reduction_%": round((1 - hyb_mape / tso_mape) * 100, 1),
        "peak_hours_mape": {k: round(v, 3) for k, v in peak_mape.items()},
        "months_hybrid_beats_tso": int((monthly["hybrid"] < monthly["tso"]).sum()),
        "top_features": imp.head(6).to_dict(),
    }
    # 4. Intraday: update the official forecast h hours ahead
    intra_rows = []
    for h in cfg["intraday"]["horizons"]:
        Xi, e = intraday_features(df, h)
        ok_i = Xi.notna().all(axis=1)
        Xi, e_i, y_i, f_i = Xi[ok_i], e[ok_i], y[ok_i], df["tso_forecast"][ok_i]
        tr_i, va_i, te_i = split(df[ok_i], Xi, cfg)
        for name, fit_mask, eval_mask in [("valid 2017", tr_i, va_i), ("test 2018", tr_i | va_i, te_i)]:
            m = lgbm(cfg["intraday"]["lightgbm"]).fit(Xi[fit_mask], e_i[fit_mask])
            upd = f_i[eval_mask] + m.predict(Xi[eval_mask])
            persist = f_i[eval_mask] + Xi[eval_mask]["err_latest"]
            base = metrics(y_i[eval_mask], f_i[eval_mask])["MAPE_%"]
            for label, pred in [("Official forecast", f_i[eval_mask]),
                                ("Official + latest error", persist),
                                ("Official + ML correction", upd)]:
                mm = metrics(y_i[eval_mask], pred)
                intra_rows.append({"split": name, "hours_ahead": h, "method": label, **mm,
                                   "error_change_vs_official_%": round((mm["MAPE_%"] / base - 1) * 100, 1)})
        if h == 1:
            lo1 = lgbm(cfg["intraday"]["lightgbm"], "quantile", q_lo).fit(Xi[tr_i | va_i], e_i[tr_i | va_i])
            hi1 = lgbm(cfg["intraday"]["lightgbm"], "quantile", q_hi).fit(Xi[tr_i | va_i], e_i[tr_i | va_i])
            a = y_i[te_i].to_numpy()
            l1 = f_i[te_i].to_numpy() + lo1.predict(Xi[te_i])
            h1 = f_i[te_i].to_numpy() + hi1.predict(Xi[te_i])
            summary["intraday_1h_interval_80_coverage"] = round(float(np.mean((a >= l1) & (a <= h1))), 3)
            summary["intraday_1h_interval_80_avg_width_MW"] = round(float(np.mean(h1 - l1)), 0)
    intra = pd.DataFrame(intra_rows).round(3)
    intra.to_csv("reports/intraday_comparison.csv", index=False)
    t18 = intra[(intra.split == "test 2018") & (intra.method == "Official + ML correction")]
    summary["intraday_test_mape_by_horizon"] = dict(zip(t18.hours_ahead.astype(int), t18["MAPE_%"]))
    summary["intraday_error_change_vs_official_%"] = dict(zip(t18.hours_ahead.astype(int),
                                                              t18["error_change_vs_official_%"]))
    print(intra[intra.split == "test 2018"].to_string(index=False))

    json.dump(summary, open("reports/metrics.json", "w"), indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
