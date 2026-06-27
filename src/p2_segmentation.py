"""
P2 - Intelligent Customer Segmentation.
Clustering with K-Means, Agglomerative (Hierarchical), DBSCAN and a SOM.
Profiles segments and flags the most profitable / highest-risk groups.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

from common import load_master, savefig, save_result, banner, PALETTE

SEG_FEATURES = [
    "age", "avg_balance", "n_transactions", "monthly_trans_freq",
    "financial_volume", "net_cashflow", "n_orders", "n_services_used",
    "n_cards", "has_loan", "loan_amount", "avg_salary",
]


def _prep(m: pd.DataFrame):
    X = m[SEG_FEATURES].copy()
    X["loan_amount"] = X["loan_amount"].fillna(0)
    X = X.fillna(X.median(numeric_only=True))
    # log-compress heavy-tailed monetary columns
    for c in ["avg_balance", "financial_volume", "loan_amount"]:
        X[c] = np.log1p(X[c].clip(lower=0))
    Xs = StandardScaler().fit_transform(X)
    return X, Xs


def run():
    banner("P2 - CUSTOMER SEGMENTATION")
    m = load_master()
    X, Xs = _prep(m)

    # ---- choose k via silhouette + elbow -------------------------------- #
    inertias, sils = [], []
    Ks = list(range(2, 9))
    for k in Ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, km.labels_, sample_size=2000, random_state=42))
    sil_best_k = int(Ks[int(np.argmax(sils))])
    # Silhouette tends to favour a trivial k=2 split here; for an *actionable*
    # business segmentation we pick the best silhouette within a 4-6 range.
    biz_range = [k for k in Ks if 4 <= k <= 6]
    best_k = int(biz_range[int(np.argmax([sils[Ks.index(k)] for k in biz_range]))])
    print(f"   silhouette-optimal k={sil_best_k}; business k chosen={best_k}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(list(Ks), inertias, "o-", color=PALETTE[0]); ax[0].set_title("Elbow (inertia)")
    ax[0].set_xlabel("k")
    ax[1].plot(list(Ks), sils, "o-", color=PALETTE[1]); ax[1].set_title("Silhouette")
    ax[1].set_xlabel("k"); ax[1].axvline(best_k, ls="--", color="grey")
    savefig(fig, "p2_kmeans_selection.png")

    # ---- final K-Means --------------------------------------------------- #
    km = KMeans(n_clusters=best_k, n_init=20, random_state=42).fit(Xs)
    m["segment"] = km.labels_
    sil_km = silhouette_score(Xs, km.labels_, sample_size=3000, random_state=42)

    # ---- Hierarchical & DBSCAN (comparison) ----------------------------- #
    sub = np.random.RandomState(42).choice(len(Xs), size=min(2500, len(Xs)), replace=False)
    agg = AgglomerativeClustering(n_clusters=best_k).fit(Xs[sub])
    sil_agg = silhouette_score(Xs[sub], agg.labels_)

    db = DBSCAN(eps=2.0, min_samples=10).fit(Xs)
    n_db_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    db_noise = float((db.labels_ == -1).mean())

    # ---- SOM ------------------------------------------------------------- #
    som_info = {}
    try:
        from minisom import MiniSom
        som = MiniSom(3, 3, Xs.shape[1], sigma=1.0, learning_rate=0.5,
                      random_seed=42)
        som.random_weights_init(Xs)
        som.train_random(Xs, 2000)
        som_cells = np.array([som.winner(x) for x in Xs])
        som_label = som_cells[:, 0] * 3 + som_cells[:, 1]
        som_info = {"n_som_nodes": int(len(np.unique(som_label))),
                    "grid": "3x3"}
        m["som_node"] = som_label
    except Exception as e:  # pragma: no cover
        som_info = {"error": str(e)}

    # ---- dendrogram ------------------------------------------------------ #
    Z = linkage(Xs[sub], method="ward")
    fig, ax = plt.subplots(figsize=(11, 4))
    dendrogram(Z, truncate_mode="level", p=5, no_labels=True, ax=ax,
               color_threshold=0.7 * max(Z[:, 2]))
    ax.set_title("Hierarchical clustering dendrogram (Ward)")
    savefig(fig, "p2_dendrogram.png")

    # ---- PCA scatter of K-Means segments -------------------------------- #
    pca = PCA(n_components=2, random_state=42).fit(Xs)
    P = pca.transform(Xs)
    fig, ax = plt.subplots(figsize=(7, 6))
    for s in range(best_k):
        mask = km.labels_ == s
        ax.scatter(P[mask, 0], P[mask, 1], s=8, alpha=0.4,
                   color=PALETTE[s % len(PALETTE)], label=f"Seg {s}")
    ax.set_title(f"Customer segments (PCA projection, k={best_k})")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
    ax.legend(markerscale=2, fontsize=8)
    savefig(fig, "p2_segments_pca.png")

    # ---- profile each segment ------------------------------------------- #
    prof = m.groupby("segment").agg(
        size=("client_id", "size"),
        avg_age=("age", "mean"),
        avg_balance=("avg_balance", "mean"),
        avg_volume=("financial_volume", "mean"),
        avg_txn=("n_transactions", "mean"),
        loan_rate=("has_loan", "mean"),
        default_rate=("loan_default", "mean"),
        card_rate=("has_card", "mean"),
        avg_services=("n_services_used", "mean"),
    ).round(2)
    # simple profitability proxy: balance * activity, scaled
    prof["profitability_index"] = (
        (prof["avg_balance"] * np.log1p(prof["avg_txn"])) /
        (prof["avg_balance"] * np.log1p(prof["avg_txn"])).max() * 100
    ).round(1)
    prof = prof.sort_values("profitability_index", ascending=False)
    print(prof)
    prof.to_csv("../outputs/p2_segment_profiles.csv")

    most_profitable = int(prof["profitability_index"].idxmax())
    highest_risk = int(prof["default_rate"].idxmax())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    prof_sorted = prof.sort_index()
    ax[0].bar(prof_sorted.index.astype(str), prof_sorted["profitability_index"],
              color=PALETTE[0])
    ax[0].set_title("Profitability index by segment"); ax[0].set_xlabel("segment")
    ax[1].bar(prof_sorted.index.astype(str), prof_sorted["default_rate"] * 100,
              color=PALETTE[1])
    ax[1].set_title("Default rate by segment (%)"); ax[1].set_xlabel("segment")
    savefig(fig, "p2_segment_economics.png")

    res = {
        "best_k": best_k,
        "silhouette_optimal_k": sil_best_k,
        "silhouette_kmeans": round(float(sil_km), 3),
        "silhouette_hierarchical": round(float(sil_agg), 3),
        "dbscan_clusters": int(n_db_clusters),
        "dbscan_noise_frac": round(db_noise, 3),
        "som": som_info,
        "most_profitable_segment": most_profitable,
        "highest_risk_segment": highest_risk,
        "segment_profiles": prof.reset_index().to_dict(orient="records"),
    }
    save_result("p2_segmentation", res)

    # persist labels for the dashboard
    m[["client_id", "account_id", "segment"]].to_csv(
        "../data/processed/client_segments.csv", index=False)
    return res


if __name__ == "__main__":
    run()
