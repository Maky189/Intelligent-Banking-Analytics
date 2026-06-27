"""
P1 - Construction of the Intelligent Client Profile (Client 360).
Produces descriptive statistics and overview figures for the integrated master
table: demographics, accounts, balances, transactions, financial volume, loans,
cards and service-usage frequency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import load_master, savefig, save_result, banner, PALETTE


PROFILE_COLS = [
    "client_id", "account_id", "gender", "age", "age_band", "region",
    "district_name", "frequency", "n_dispositions", "avg_balance", "last_balance",
    "n_transactions", "monthly_trans_freq", "financial_volume", "net_cashflow",
    "has_loan", "loan_amount", "status", "has_card", "n_cards", "card_type",
    "n_orders", "n_services_used", "avg_salary", "unemployment_96",
]


def run():
    banner("P1 - CLIENT 360 PROFILE")
    m = load_master()

    profile = m[[c for c in PROFILE_COLS if c in m.columns]].copy()
    profile.to_csv("../data/processed/client_profile.csv", index=False)

    summary = {
        "n_clients": int(m["client_id"].nunique()),
        "n_accounts": int(m["account_id"].nunique()),
        "pct_female": round(100 * (m["gender"] == "F").mean(), 1),
        "pct_male": round(100 * (m["gender"] == "M").mean(), 1),
        "avg_age": round(m["age"].mean(), 1),
        "avg_balance_mean": round(m["avg_balance"].mean(), 1),
        "avg_balance_median": round(m["avg_balance"].median(), 1),
        "avg_transactions": round(m["n_transactions"].mean(), 1),
        "avg_financial_volume": round(m["financial_volume"].mean(), 1),
        "pct_with_loan": round(100 * m["has_loan"].mean(), 1),
        "pct_with_card": round(100 * m["has_card"].mean(), 1),
        "n_regions": int(m["region"].nunique()),
        "avg_services_used": round(m["n_services_used"].mean(), 2),
    }
    for k, v in summary.items():
        print(f"   {k:24s}: {v}")
    save_result("p1_profile", summary)

    # ---- figure: 6-panel overview ---------------------------------------- #
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))

    ax[0, 0].hist(m["age"].dropna(), bins=30, color=PALETTE[0], edgecolor="white")
    ax[0, 0].set_title("Age distribution"); ax[0, 0].set_xlabel("age")

    gv = m["gender"].value_counts()
    ax[0, 1].bar(gv.index, gv.values, color=[PALETTE[1], PALETTE[2]])
    ax[0, 1].set_title("Gender")

    bal = m["avg_balance"].clip(upper=m["avg_balance"].quantile(0.99))
    ax[0, 2].hist(bal.dropna(), bins=30, color=PALETTE[3], edgecolor="white")
    ax[0, 2].set_title("Avg balance (clipped p99)"); ax[0, 2].set_xlabel("CZK")

    ax[1, 0].hist(m["n_transactions"].clip(upper=m["n_transactions"].quantile(0.99)),
                  bins=30, color=PALETTE[4], edgecolor="white")
    ax[1, 0].set_title("# transactions / account")

    rv = m["region"].value_counts()
    ax[1, 1].barh(rv.index, rv.values, color=PALETTE[5])
    ax[1, 1].set_title("Clients per region"); ax[1, 1].invert_yaxis()

    prod = pd.Series({
        "has_card": m["has_card"].mean() * 100,
        "has_loan": m["has_loan"].mean() * 100,
        "uses_orders": (m["n_orders"] > 0).mean() * 100,
    })
    ax[1, 2].bar(prod.index, prod.values, color=PALETTE[6])
    ax[1, 2].set_title("Product penetration (%)")

    fig.suptitle("Client 360 - Portfolio Overview", fontsize=14, y=1.02)
    savefig(fig, "p1_overview.png")

    # ---- figure: card type & frequency ---------------------------------- #
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cv = m["card_type"].value_counts()
    ax[0].bar(cv.index, cv.values, color=PALETTE[:len(cv)])
    ax[0].set_title("Card type penetration")
    fv = m["frequency"].value_counts()
    ax[1].bar(fv.index, fv.values, color=PALETTE[2])
    ax[1].set_title("Statement frequency"); ax[1].tick_params(axis="x", rotation=20)
    savefig(fig, "p1_products.png")

    print("   client_profile.csv written")
    return summary


if __name__ == "__main__":
    run()
