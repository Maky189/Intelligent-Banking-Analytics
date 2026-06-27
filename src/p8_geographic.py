"""
P8 - Geographic & Socio-economic Analysis.
Uses the DISTRICT table to study how unemployment, crime and average salary
relate to banking-service usage and credit risk, aggregated to district level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr

from common import load_master, savefig, save_result, banner, PALETTE


def run():
    banner("P8 - GEOGRAPHIC & SOCIO-ECONOMIC ANALYSIS")
    m = load_master()

    dist = m.groupby("district_id").agg(
        district_name=("district_name", "first"),
        region=("region", "first"),
        n_clients=("client_id", "size"),
        avg_salary=("avg_salary", "first"),
        unemployment=("unemployment_96", "first"),
        crime_rate=("crime_rate_96", "first"),
        entrepreneurs=("entrepreneurs_per_1000", "first"),
        ratio_urban=("ratio_urban", "first"),
        avg_balance=("avg_balance", "mean"),
        avg_volume=("financial_volume", "mean"),
        loan_rate=("has_loan", "mean"),
        default_rate=("loan_default", "mean"),
        card_rate=("has_card", "mean"),
        services=("n_services_used", "mean"),
        txn=("n_transactions", "mean"),
    ).reset_index()
    dist["default_rate"] = dist["default_rate"].fillna(0)
    dist.to_csv("../outputs/p8_district_summary.csv", index=False)

    # ---- correlation matrix of socio-economic vs banking outcomes ------- #
    socio = ["avg_salary", "unemployment", "crime_rate", "entrepreneurs", "ratio_urban"]
    bank = ["avg_balance", "avg_volume", "loan_rate", "default_rate", "card_rate",
            "services", "txn"]
    corr = dist[socio + bank].corr().loc[socio, bank]

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(bank))); ax.set_xticklabels(bank, rotation=35, ha="right")
    ax.set_yticks(range(len(socio))); ax.set_yticklabels(socio)
    for i in range(len(socio)):
        for j in range(len(bank)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    ax.set_title("P8 - socio-economic vs banking-outcome correlations")
    fig.colorbar(im, fraction=0.025)
    savefig(fig, "p8_correlation.png")

    # ---- key relationships scatter -------------------------------------- #
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    pairs = [("unemployment", "default_rate", "Unemployment vs default rate"),
             ("avg_salary", "avg_balance", "Avg salary vs avg balance"),
             ("crime_rate", "services", "Crime rate vs services used")]
    stats = {}
    for k, (xc, yc, title) in enumerate(pairs):
        x, y = dist[xc], dist[yc]
        ax[k].scatter(x, y, s=40, color=PALETTE[k], alpha=0.7)
        if x.notna().sum() > 3:
            b, a = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax[k].plot(xs, a + b*xs, "--", color="grey")
            r, p = pearsonr(x, y)
            stats[f"{xc}_vs_{yc}"] = {"pearson_r": round(float(r), 3),
                                     "p_value": round(float(p), 4)}
            ax[k].set_title(f"{title}\nr={r:.2f} (p={p:.3f})")
        ax[k].set_xlabel(xc); ax[k].set_ylabel(yc)
    savefig(fig, "p8_relationships.png")

    # ---- Prague vs rest highlight --------------------------------------- #
    prague = dist[dist["district_name"].str.contains("Praha", na=False)]
    res = {
        "n_districts": int(len(dist)),
        "correlations": stats,
        "highest_default_district": dist.loc[dist["default_rate"].idxmax(),
                                             "district_name"],
        "highest_balance_district": dist.loc[dist["avg_balance"].idxmax(),
                                             "district_name"],
        "corr_unemp_default": round(float(dist["unemployment"].corr(dist["default_rate"])), 3),
        "corr_salary_balance": round(float(dist["avg_salary"].corr(dist["avg_balance"])), 3),
        "corr_salary_cardrate": round(float(dist["avg_salary"].corr(dist["card_rate"])), 3),
    }
    for k, v in res.items():
        if not isinstance(v, dict):
            print(f"   {k}: {v}")
    save_result("p8_geographic", res)
    return res


if __name__ == "__main__":
    run()
