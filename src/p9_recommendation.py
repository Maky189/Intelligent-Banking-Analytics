"""
P9 - Banking Recommendation System.
Hybrid recommender:
  * Propensity models (logistic regression) estimate each client's probability
    of adopting a product they don't yet hold (credit card, loan, premium card).
  * Business rules convert propensities + eligibility into ranked recommendations
    (credit cards, loans, financial products) from the client profile.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from common import load_master, savefig, save_result, banner, PALETTE

BASE_FEATURES = [
    "age", "avg_balance", "n_transactions", "monthly_trans_freq",
    "financial_volume", "net_cashflow", "n_orders", "n_services_used",
    "n_dispositions", "avg_salary", "unemployment_96",
]


def _propensity(m, target, extra_drop=()):
    feats = [f for f in BASE_FEATURES if f not in extra_drop]
    X = m[feats].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    y = (target if isinstance(target, pd.Series) else m[target]).astype(int)
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    proba = cross_val_predict(clf, Xs, y, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, proba)
    clf.fit(Xs, y)
    return proba, auc, dict(zip(feats, clf.coef_[0]))


def run():
    banner("P9 - RECOMMENDATION SYSTEM")
    m = load_master().copy()

    # propensity to hold a card (among all), and a loan
    p_card, auc_card, coef_card = _propensity(m, "has_card")
    p_loan, auc_loan, coef_loan = _propensity(m, "has_loan")
    p_premium, auc_prem, _ = _propensity(
        m, m["card_type"].isin(["gold", "classic"]).astype(int).rename("premium"))
    m["propensity_card"] = p_card
    m["propensity_loan"] = p_loan
    m["propensity_premium"] = p_premium
    print(f"   propensity AUC  card={auc_card:.3f}  loan={auc_loan:.3f}  "
          f"premium={auc_prem:.3f}")

    # ---- rule-based ranked recommendations ------------------------------ #
    recs = []
    bal_hi = m["avg_balance"].quantile(0.7)
    vol_hi = m["financial_volume"].quantile(0.7)
    for _, r in m.iterrows():
        rl = []
        if r["has_card"] == 0 and r["propensity_card"] > 0.5:
            tier = "gold" if (r["avg_balance"] > bal_hi and r["financial_volume"] > vol_hi) \
                else "classic"
            rl.append(f"credit_card:{tier}")
        if r["has_loan"] == 0 and r["propensity_loan"] > 0.5 and r["net_cashflow"] > 0:
            rl.append("personal_loan")
        if r["avg_balance"] > bal_hi and r["n_services_used"] < 2:
            rl.append("savings_investment_product")
        if r["card_type"] == "classic" and r["avg_balance"] > bal_hi:
            rl.append("upgrade_to_gold")
        if r["monthly_trans_freq"] > m["monthly_trans_freq"].median() and r["has_card"] == 0:
            rl.append("contactless_debit_card")
        recs.append("; ".join(rl) if rl else "maintain_relationship")
    m["recommendations"] = recs

    out = m[["client_id", "account_id", "card_type", "has_card", "has_loan",
             "avg_balance", "propensity_card", "propensity_loan",
             "propensity_premium", "recommendations"]].copy()
    out.round(3).to_csv("../data/processed/client_recommendations.csv", index=False)

    rec_counts = (pd.Series("; ".join(recs).split("; ")).value_counts())
    print(rec_counts.head(10))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = rec_counts.head(8).iloc[::-1]
    ax.barh(top.index, top.values, color=PALETTE[0])
    ax.set_title("P9 - recommendation frequency across portfolio")
    savefig(fig, "p9_recommendations.png")

    # ---- propensity distributions --------------------------------------- #
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for k, (col, t) in enumerate([("propensity_card", "card"),
                                  ("propensity_loan", "loan"),
                                  ("propensity_premium", "premium card")]):
        ax[k].hist(m[col], bins=30, color=PALETTE[k], edgecolor="white")
        ax[k].set_title(f"Propensity: {t}"); ax[k].set_xlabel("P(adopt)")
    savefig(fig, "p9_propensity.png")

    res = {
        "auc_card": round(float(auc_card), 3),
        "auc_loan": round(float(auc_loan), 3),
        "auc_premium": round(float(auc_prem), 3),
        "recommendation_counts": rec_counts.head(10).to_dict(),
        "n_clients_with_action": int((m["recommendations"] != "maintain_relationship").sum()),
        "top_card_drivers": dict(sorted(coef_card.items(),
                                        key=lambda kv: -abs(kv[1]))[:5]),
    }
    save_result("p9_recommendation", res)
    return res


if __name__ == "__main__":
    run()
