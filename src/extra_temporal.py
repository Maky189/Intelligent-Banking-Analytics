"""
Extra Challenge - "PKDD'99 vs PKDD 2000" comparison.

The PKDD'99 and PKDD 2000 Discovery Challenges share the SAME underlying Czech
"Berka" financial database. To make the requested comparison meaningful we
construct two pseudo-bases via a TEMPORAL split on account opening date:

    BASE_A ("PKDD'99")  = accounts opened on/before the median open date
    BASE_B ("PKDD 2000")= accounts opened after the median open date

We then compare, across the two bases:
  * client-profile differences,
  * credit-scoring model quality (AUC) trained within each base,
  * feature importances,
  * cross-base generalization (train on one, test on the other).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from common import load_master, savefig, save_result, banner, PALETTE
from p4_credit_scoring import FEATURES, get_scoring_data


def run():
    banner("EXTRA - PKDD'99 vs PKDD 2000 (temporal split)")
    m = load_master()
    cutoff = m["account_open_date"].median()
    m = m.assign(base=np.where(m["account_open_date"] <= cutoff, "PKDD99", "PKDD2000"))
    print(f"   cutoff open-date = {cutoff.date()}")
    print("   sizes:", m["base"].value_counts().to_dict())

    # ---- profile differences -------------------------------------------- #
    prof = m.groupby("base").agg(
        n=("client_id", "size"),
        avg_age=("age", "mean"),
        avg_balance=("avg_balance", "mean"),
        avg_txn=("n_transactions", "mean"),
        loan_rate=("has_loan", "mean"),
        default_rate=("loan_default", "mean"),
        card_rate=("has_card", "mean"),
        services=("n_services_used", "mean"),
    ).round(2)
    print(prof.T)
    prof.to_csv("../outputs/extra_profile_by_base.csv")

    # ---- credit scoring within and across each base (leakage-free) ------ #
    loans = get_scoring_data()
    loans = loans.assign(base=np.where(loans["account_open_date"] <= cutoff,
                                       "PKDD99", "PKDD2000"))
    feats = FEATURES + ["loan_to_salary", "payment_to_preinflow"]

    def prep(df):
        X = df[feats].replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median(numeric_only=True))
        y = df["target_bad"].astype(int)
        return X, y

    A = loans[loans["base"] == "PKDD99"]
    B = loans[loans["base"] == "PKDD2000"]
    XA, yA = prep(A); XB, yB = prep(B)

    def auc_within(X, y):
        # simple 70/30 holdout
        n = len(X); idx = np.random.RandomState(0).permutation(n)
        cut = int(0.7 * n)
        tr, te = idx[:cut], idx[cut:]
        sc = StandardScaler().fit(X.iloc[tr])
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                     random_state=42, n_jobs=-1)
        clf.fit(X.iloc[tr], y.iloc[tr])
        return roc_auc_score(y.iloc[te], clf.predict_proba(X.iloc[te])[:, 1]), clf

    auc_A, clfA = auc_within(XA, yA)
    auc_B, clfB = auc_within(XB, yB)

    # cross-base generalization
    clfA_full = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=42, n_jobs=-1).fit(XA, yA)
    clfB_full = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=42, n_jobs=-1).fit(XB, yB)
    auc_A_on_B = roc_auc_score(yB, clfA_full.predict_proba(XB)[:, 1])
    auc_B_on_A = roc_auc_score(yA, clfB_full.predict_proba(XA)[:, 1])
    print(f"   AUC within A={auc_A:.3f}  within B={auc_B:.3f}  "
          f"A->B={auc_A_on_B:.3f}  B->A={auc_B_on_A:.3f}")

    # ---- feature importance comparison ---------------------------------- #
    impA = pd.Series(clfA_full.feature_importances_, index=feats)
    impB = pd.Series(clfB_full.feature_importances_, index=feats)
    imp = pd.DataFrame({"PKDD99": impA, "PKDD2000": impB})
    imp["mean"] = imp.mean(axis=1)
    imp = imp.sort_values("mean").tail(10)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    yy = np.arange(len(imp)); w = 0.4
    ax[0].barh(yy - w/2, imp["PKDD99"], w, label="PKDD'99", color=PALETTE[0])
    ax[0].barh(yy + w/2, imp["PKDD2000"], w, label="PKDD 2000", color=PALETTE[1])
    ax[0].set_yticks(yy); ax[0].set_yticklabels(imp.index, fontsize=8)
    ax[0].set_title("Feature importance by base"); ax[0].legend()

    bars = {"within A": auc_A, "within B": auc_B,
            "A->B": auc_A_on_B, "B->A": auc_B_on_A}
    ax[1].bar(list(bars), list(bars.values()),
              color=[PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]])
    ax[1].set_ylim(0, 1); ax[1].set_title("Credit-scoring AUC: within vs cross-base")
    ax[1].axhline(0.5, ls="--", color="grey")
    savefig(fig, "extra_base_comparison.png")

    res = {
        "cutoff_date": str(cutoff.date()),
        "base_sizes": m["base"].value_counts().to_dict(),
        "profile_by_base": prof.reset_index().to_dict(orient="records"),
        "auc_within_pkdd99": round(float(auc_A), 3),
        "auc_within_pkdd2000": round(float(auc_B), 3),
        "auc_train99_test2000": round(float(auc_A_on_B), 3),
        "auc_train2000_test99": round(float(auc_B_on_A), 3),
        "top_features_pkdd99": impA.sort_values(ascending=False).head(5).round(3).to_dict(),
        "top_features_pkdd2000": impB.sort_values(ascending=False).head(5).round(3).to_dict(),
    }
    save_result("extra_temporal", res)
    return res


if __name__ == "__main__":
    run()
