"""
P4 - Credit Scoring System.
Binary classification of loan outcome:  good (status A/C) vs bad/default (B/D).
Reports Accuracy, Precision, Recall, F1 and ROC-AUC, with ROC curves and a
probability-based score card. Trained only on accounts that actually took a loan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from xgboost import XGBClassifier

from common import savefig, save_result, banner, PALETTE
from data_prep import build_loan_scoring_table

# Predictors known AT loan-application time (pre-loan behaviour + terms +
# demographics + district). Deliberately excludes any post-loan balance feature
# so a defaulted account cannot be identified by its later negative balance.
FEATURES = [
    "age_at_loan", "account_age_at_loan",
    "pre_n_trans", "pre_avg_balance", "pre_min_balance", "pre_std_balance",
    "pre_avg_trans_amount", "pre_monthly_freq", "pre_net_cashflow",
    "pre_credit_debit_ratio",
    "loan_amount", "loan_duration", "loan_payment",
    "pre_has_card", "n_orders", "total_order_amount",
    "avg_salary", "unemployment_96", "crime_rate_96", "entrepreneurs_per_1000",
]


def get_scoring_data():
    d = build_loan_scoring_table()
    d["target_bad"] = d["loan_default"].astype(int)
    # loan affordability ratios computed from PRE-loan info only
    d["loan_to_salary"] = d["loan_amount"] / d["avg_salary"].replace(0, np.nan)
    d["payment_to_preinflow"] = d["loan_payment"] / (
        d["pre_total_credit"] / (d["pre_span_days"] / 30.0)).replace(0, np.nan)
    return d


def run():
    banner("P4 - CREDIT SCORING (leakage-free, pre-loan features)")
    d = get_scoring_data()
    feats = FEATURES + ["loan_to_salary", "payment_to_preinflow"]
    print(f"   loans={len(d)}  bad_rate={d['target_bad'].mean():.3f}")

    X = d[feats].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median(numeric_only=True))
    y = d["target_bad"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y,
                                          random_state=42)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    models = {
        "LogReg": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
        "RandomForest": (RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                                random_state=42, n_jobs=-1), False),
        "XGBoost": (XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.05,
                                  subsample=0.9, scale_pos_weight=pos_weight,
                                  eval_metric="auc", random_state=42, n_jobs=-1), False),
    }

    scores, roc_data = {}, {}
    best_name, best_auc, best_proba = None, -1, None
    for name, (clf, scaled) in models.items():
        Xtr_use, Xte_use = (Xtr_s, Xte_s) if scaled else (Xtr, Xte)
        clf.fit(Xtr_use, ytr)
        proba = clf.predict_proba(Xte_use)[:, 1]
        pred = (proba >= 0.5).astype(int)
        auc = roc_auc_score(yte, proba)
        scores[name] = {
            "accuracy": round(accuracy_score(yte, pred), 4),
            "precision": round(precision_score(yte, pred, zero_division=0), 4),
            "recall": round(recall_score(yte, pred, zero_division=0), 4),
            "f1": round(f1_score(yte, pred, zero_division=0), 4),
            "roc_auc": round(auc, 4),
        }
        fpr, tpr, _ = roc_curve(yte, proba)
        roc_data[name] = (fpr, tpr, auc)
        print(f"   {name:12s}  " + "  ".join(f"{k}={v}" for k, v in scores[name].items()))
        if auc > best_auc:
            best_name, best_auc, best_proba, best_pred = name, auc, proba, pred

    # cross-validated AUC of best model family
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_clf, cv_scaled = models[best_name]
    cv_auc = cross_val_score(cv_clf, sc.transform(X) if cv_scaled else X, y,
                             cv=cv, scoring="roc_auc")
    print(f"   {best_name} 5-fold CV AUC = {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")

    # ---- ROC curves ----------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for i, (name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, color=PALETTE[i], label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("P4 - Credit scoring ROC curves"); ax.legend(loc="lower right")
    savefig(fig, "p4_roc.png")

    # ---- confusion matrix + score distribution -------------------------- #
    cm = confusion_matrix(yte, best_pred)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    im = ax[0].imshow(cm, cmap="Oranges")
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["good", "bad"])
    ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["good", "bad"])
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center",
                       color="white" if cm[i, j] > cm.max()/2 else "black")
    ax[0].set_title(f"Confusion matrix - {best_name}")
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true")

    ax[1].hist(best_proba[yte.values == 0], bins=25, alpha=0.6, label="good",
               color=PALETTE[2])
    ax[1].hist(best_proba[yte.values == 1], bins=25, alpha=0.6, label="bad",
               color=PALETTE[1])
    ax[1].set_title("Predicted default probability"); ax[1].legend()
    ax[1].set_xlabel("P(default)")
    savefig(fig, "p4_confusion_scores.png")

    res = {
        "n_loans": int(len(d)),
        "bad_rate": round(float(y.mean()), 4),
        "scores": scores,
        "best_model": best_name,
        "cv_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_auc_std": round(float(cv_auc.std()), 4),
    }
    save_result("p4_credit_scoring", res)
    return res


if __name__ == "__main__":
    run()
