"""
P3 - Customer Classification (Excellent / Good / Regular / Risk).

We derive an ordinal customer-quality label from observable behaviour:
  - loan repayment status (defaulted clients are penalised heavily)
  - financial stability  (balance level, positive net cash-flow)
  - engagement           (transaction frequency, services, products)
A composite score is bucketed into the four classes, then RandomForest,
XGBoost, SVM and an MLP neural network are trained to reproduce / predict it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)
from xgboost import XGBClassifier

from common import load_master, savefig, save_result, banner, PALETTE

CLASSES = ["Risk", "Regular", "Good", "Excellent"]


def build_label(m: pd.DataFrame) -> pd.Series:
    """Composite 0-100 quality score -> 4 ordinal buckets."""
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    score = (
        0.30 * z(np.log1p(m["avg_balance"].clip(lower=0)))
        + 0.20 * z(np.log1p(m["financial_volume"]))
        + 0.15 * z(m["monthly_trans_freq"].fillna(0))
        + 0.10 * z(m["n_services_used"])
        + 0.10 * z(m["net_cashflow"].fillna(0))
        + 0.15 * z(m["has_card"].astype(float))
    )
    # heavy penalty for defaulted loans, reward for cleanly running/closed loans
    score = score - 1.5 * m["loan_default"].fillna(0)
    score = score + 0.3 * ((m["has_loan"] == 1) & (m["loan_default"] == 0)).astype(float)
    q = pd.qcut(score.rank(method="first"), 4, labels=CLASSES)
    return q.astype(str)


FEATURES = [
    "age", "avg_balance", "last_balance", "std_balance", "n_transactions",
    "monthly_trans_freq", "financial_volume", "net_cashflow", "credit_debit_ratio",
    "n_orders", "n_services_used", "n_cards", "has_card", "has_loan",
    "n_dispositions", "avg_salary", "unemployment_96",
]


def _Xy(m):
    y = build_label(m)
    X = m[FEATURES].copy()
    X["credit_debit_ratio"] = X["credit_debit_ratio"].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    return X, y


def run():
    banner("P3 - CUSTOMER CLASSIFICATION")
    m = load_master()
    X, y = _Xy(m)
    print("   class balance:\n", y.value_counts())

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=42)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    ycodes = {c: i for i, c in enumerate(CLASSES)}
    ytr_i = ytr.map(ycodes); yte_i = yte.map(ycodes)

    models = {
        "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=42,
                                                n_jobs=-1), False),
        "XGBoost": (XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                                  subsample=0.9, eval_metric="mlogloss",
                                  random_state=42, n_jobs=-1), True),
        "SVM": (SVC(kernel="rbf", C=2.0, probability=False, random_state=42), True),
        "NeuralNet": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                                    random_state=42), True),
    }

    scores = {}
    best_name, best_f1, best_model = None, -1, None
    for name, (clf, scaled) in models.items():
        if name == "XGBoost":
            clf.fit(Xtr_s if scaled else Xtr, ytr_i)
            pred_i = clf.predict(Xte_s if scaled else Xte)
            pred = pd.Series(pred_i).map({v: k for k, v in ycodes.items()})
            ytrue = yte
        else:
            clf.fit(Xtr_s if scaled else Xtr, ytr)
            pred = clf.predict(Xte_s if scaled else Xte)
            ytrue = yte
        acc = accuracy_score(ytrue, pred)
        f1 = f1_score(ytrue, pred, average="macro")
        scores[name] = {"accuracy": round(acc, 4), "f1_macro": round(f1, 4)}
        print(f"   {name:12s}  acc={acc:.3f}  f1_macro={f1:.3f}")
        if f1 > best_f1:
            best_name, best_f1, best_model = name, f1, clf

    # ---- model comparison bar ------------------------------------------- #
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(scores)
    accs = [scores[n]["accuracy"] for n in names]
    f1s = [scores[n]["f1_macro"] for n in names]
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w/2, accs, w, label="accuracy", color=PALETTE[0])
    ax.bar(x + w/2, f1s, w, label="f1_macro", color=PALETTE[1])
    ax.set_xticks(x); ax.set_xticklabels(names); ax.legend()
    ax.set_title("P3 - classifier comparison"); ax.set_ylim(0, 1)
    savefig(fig, "p3_model_comparison.png")

    # ---- confusion matrix of best model --------------------------------- #
    if best_name == "XGBoost":
        pred_best = pd.Series(best_model.predict(Xte_s)).map({v: k for k, v in ycodes.items()})
    else:
        pred_best = best_model.predict(Xte_s if best_name in ("SVM", "NeuralNet") else Xte)
    cm = confusion_matrix(yte, pred_best, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=30)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    ax.set_title(f"Confusion matrix - {best_name}")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.colorbar(im, fraction=0.046)
    savefig(fig, "p3_confusion.png")

    # ---- feature importance (RF) ---------------------------------------- #
    rf = models["RandomForest"][0]
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp.index, imp.values, color=PALETTE[2])
    ax.set_title("P3 - feature importance (RandomForest)")
    savefig(fig, "p3_feature_importance.png")

    res = {
        "scores": scores,
        "best_model": best_name,
        "class_distribution": y.value_counts().to_dict(),
        "top_features": imp.sort_values(ascending=False).head(8).round(4).to_dict(),
        "report": classification_report(yte, pred_best, output_dict=True),
    }
    save_result("p3_classification", res)

    # persist labels for the dashboard
    m["customer_class"] = y.values
    m[["client_id", "account_id", "customer_class"]].to_csv(
        "../data/processed/client_classes.csv", index=False)
    return res


if __name__ == "__main__":
    run()
