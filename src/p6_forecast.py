"""
P6 - Financial Forecasting (regression).
Predicts a continuous client-value target. Primary target = average account
balance (a proxy for client value / future profitability); we also report a
secondary target = financial volume. Models: Linear Regression, Random Forest
Regressor, Gradient Boosting. Metrics: RMSE, MAE, MAPE, R2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from common import load_master, savefig, save_result, banner, PALETTE

# predictors that do NOT leak the target
FEATURES = [
    "age", "n_transactions", "monthly_trans_freq", "n_credit", "n_debit",
    "avg_trans_amount", "n_orders", "total_order_amount", "n_services_used",
    "n_cards", "has_card", "has_loan", "n_dispositions", "account_age_days",
    "avg_salary", "unemployment_96", "entrepreneurs_per_1000", "ratio_urban",
]


def _mape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    mask = np.abs(y) > 1e-6
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


def _fit_eval(X, y, target_name):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    models = {
        "LinearRegression": (LinearRegression(), True),
        "RandomForest": (RandomForestRegressor(n_estimators=400, random_state=42,
                                               n_jobs=-1), False),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                       random_state=42), False),
    }
    scores, preds = {}, {}
    best_name, best_r2, best_model = None, -1e9, None
    for name, (mdl, scaled) in models.items():
        Xtr_u, Xte_u = (Xtr_s, Xte_s) if scaled else (Xtr, Xte)
        mdl.fit(Xtr_u, ytr)
        p = mdl.predict(Xte_u)
        rmse = float(np.sqrt(mean_squared_error(yte, p)))
        scores[name] = {
            "RMSE": round(rmse, 2),
            "MAE": round(float(mean_absolute_error(yte, p)), 2),
            "MAPE": round(_mape(yte, p), 2),
            "R2": round(float(r2_score(yte, p)), 4),
        }
        preds[name] = (yte, p)
        print(f"   [{target_name}] {name:18s} " +
              "  ".join(f"{k}={v}" for k, v in scores[name].items()))
        if scores[name]["R2"] > best_r2:
            best_name, best_r2, best_model = name, scores[name]["R2"], mdl
    return scores, preds, best_name, best_model, (Xtr if best_name != "LinearRegression" else Xtr_s)


def run():
    banner("P6 - FINANCIAL FORECASTING")
    m = load_master()
    X = m[FEATURES].copy().replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    # primary target: average balance (clip extreme tail for stability)
    y1 = m["avg_balance"].clip(upper=m["avg_balance"].quantile(0.99)).fillna(0)
    s1, preds1, best1, model1, _ = _fit_eval(X, y1, "avg_balance")

    # secondary target: financial volume — predicted from PROFILE features only
    # (demographics, district, products, tenure). We deliberately exclude the
    # transaction count/amount features, since volume is ~ their product and would
    # otherwise be reconstructed trivially rather than genuinely predicted.
    profile_only = [f for f in FEATURES if f not in (
        "avg_trans_amount", "n_credit", "n_debit", "n_transactions",
        "monthly_trans_freq", "total_order_amount")]
    X2 = X[profile_only]
    y2 = m["financial_volume"].clip(upper=m["financial_volume"].quantile(0.99)).fillna(0)
    s2, preds2, best2, _, _ = _fit_eval(X2, y2, "financial_volume")

    # ---- predicted vs actual scatter (best model, primary target) ------- #
    yte, p = preds1[best1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(yte, p, s=8, alpha=0.3, color=PALETTE[0])
    lim = [0, max(yte.max(), p.max())]
    ax[0].plot(lim, lim, "--", color="grey")
    ax[0].set_xlabel("actual avg balance"); ax[0].set_ylabel("predicted")
    ax[0].set_title(f"P6 - {best1}: predicted vs actual (avg_balance)")

    names = list(s1)
    r2s = [s1[n]["R2"] for n in names]
    ax[1].bar(names, r2s, color=PALETTE[1])
    ax[1].set_title("R2 by model (avg_balance)"); ax[1].set_ylim(0, 1)
    ax[1].tick_params(axis="x", rotation=15)
    savefig(fig, "p6_forecast.png")

    # ---- feature importance for value drivers --------------------------- #
    if hasattr(model1, "feature_importances_"):
        imp = pd.Series(model1.feature_importances_, index=FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(imp.index, imp.values, color=PALETTE[2])
        ax.set_title(f"P6 - value drivers ({best1})")
        savefig(fig, "p6_value_drivers.png")
        drivers = imp.sort_values(ascending=False).head(8).round(4).to_dict()
    else:
        drivers = {}

    res = {
        "target_avg_balance": {"scores": s1, "best_model": best1},
        "target_financial_volume": {"scores": s2, "best_model": best2},
        "value_drivers": drivers,
    }
    save_result("p6_forecast", res)
    return res


if __name__ == "__main__":
    run()
