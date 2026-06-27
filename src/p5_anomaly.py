"""
P5 - Fraud & Anomaly Detection.
Unsupervised detection of unusual financial behaviour at two grains:

  (a) account level  - clients whose aggregate behaviour is atypical
  (b) transaction level - individual movements far from the account's norm

Models: Isolation Forest and Local Outlier Factor (LOF). A lightweight PCA
reconstruction-error detector stands in for an autoencoder (same principle,
no deep-learning dependency).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA

from common import load_master, savefig, save_result, banner, PALETTE
from data_prep import load_trans

ACC_FEATURES = [
    "avg_balance", "std_balance", "max_balance", "n_transactions",
    "monthly_trans_freq", "financial_volume", "avg_trans_amount",
    "net_cashflow", "n_card_ops",
]


def account_level(m):
    X = m[ACC_FEATURES].copy().replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    Xs = StandardScaler().fit_transform(X)

    iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=42)
    iso_flag = iso.fit_predict(Xs) == -1
    iso_score = -iso.score_samples(Xs)

    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.03)
    lof_flag = lof.fit_predict(Xs) == -1

    # PCA reconstruction error (autoencoder surrogate)
    pca = PCA(n_components=3, random_state=42).fit(Xs)
    recon = pca.inverse_transform(pca.transform(Xs))
    recon_err = ((Xs - recon) ** 2).mean(axis=1)
    recon_flag = recon_err > np.quantile(recon_err, 0.97)

    m = m.copy()
    m["iso_anomaly"] = iso_flag
    m["lof_anomaly"] = lof_flag
    m["recon_anomaly"] = recon_flag
    m["anomaly_votes"] = (iso_flag.astype(int) + lof_flag.astype(int)
                          + recon_flag.astype(int))
    m["iso_score"] = iso_score

    agree = float((m["anomaly_votes"] >= 2).mean())
    print(f"   account-level: iso={iso_flag.sum()}  lof={lof_flag.sum()}  "
          f"pca={recon_flag.sum()}  >=2-vote={(m['anomaly_votes']>=2).sum()}")

    # viz: PCA 2D with anomalies
    P = PCA(n_components=2, random_state=42).fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(P[~iso_flag, 0], P[~iso_flag, 1], s=6, alpha=0.3,
               color=PALETTE[0], label="normal")
    ax.scatter(P[iso_flag, 0], P[iso_flag, 1], s=22, color=PALETTE[1],
               label="anomaly (IsoForest)", edgecolor="black", linewidth=0.3)
    ax.set_title("P5 - account-level anomalies (PCA)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend()
    savefig(fig, "p5_account_anomalies.png")

    m[["client_id", "account_id", "iso_anomaly", "lof_anomaly",
       "recon_anomaly", "anomaly_votes", "iso_score"]].to_csv(
        "../data/processed/account_anomalies.csv", index=False)
    return {
        "iso_flagged": int(iso_flag.sum()),
        "lof_flagged": int(lof_flag.sum()),
        "pca_flagged": int(recon_flag.sum()),
        "consensus_2plus": int((m["anomaly_votes"] >= 2).sum()),
        "consensus_frac": round(agree, 4),
    }


def transaction_level(sample_accounts=4000):
    """Flag single transactions that deviate strongly from their account norm."""
    trans = load_trans()
    # robust per-account z-score of transaction amount
    grp = trans.groupby("account_id")["amount"]
    med = grp.transform("median")
    raw_mad = grp.transform(lambda s: (s - s.median()).abs().median())
    # floor MAD so accounts with many identical recurring amounts (MAD~0)
    # don't explode the z-score for any tiny deviation
    mad = np.maximum(raw_mad, 0.10 * med.abs()).replace(0, np.nan)
    mad = mad.fillna(trans["amount"].abs().median())
    trans["amount_z"] = (trans["amount"] - med) / (1.4826 * mad)
    trans["is_outlier_txn"] = trans["amount_z"].abs() > 6
    rate = float(trans["is_outlier_txn"].mean())
    print(f"   transaction-level: {int(trans['is_outlier_txn'].sum()):,} / "
          f"{len(trans):,} flagged ({rate*100:.3f}%)")

    fig, ax = plt.subplots(figsize=(8, 4))
    z = trans["amount_z"].clip(-15, 15)
    ax.hist(z, bins=80, color=PALETTE[3], edgecolor="white")
    ax.axvline(6, ls="--", color=PALETTE[1]); ax.axvline(-6, ls="--", color=PALETTE[1])
    ax.set_title("P5 - robust z-score of transaction amounts (per account)")
    ax.set_xlabel("modified z-score"); ax.set_yscale("log")
    savefig(fig, "p5_txn_zscore.png")

    top = (trans.loc[trans["is_outlier_txn"],
                     ["account_id", "trans_date", "type", "operation", "amount",
                      "balance", "amount_z"]]
           .reindex(trans["amount_z"].abs().sort_values(ascending=False).index)
           .head(20))
    top.to_csv("../outputs/p5_top_suspicious_txn.csv", index=False)
    return {"n_transactions": int(len(trans)),
            "flagged_txn": int(trans["is_outlier_txn"].sum()),
            "flagged_rate": round(rate, 5)}


def run():
    banner("P5 - FRAUD & ANOMALY DETECTION")
    m = load_master()
    acc = account_level(m)
    txn = transaction_level()
    res = {"account_level": acc, "transaction_level": txn}
    save_result("p5_anomaly", res)
    return res


if __name__ == "__main__":
    run()
