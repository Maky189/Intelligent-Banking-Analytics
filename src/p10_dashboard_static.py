"""
P10 - Static executive-dashboard panel.
Single-figure summary (for the report / PDF) combining the key indicators:
portfolio KPIs, segmentation, customer classes, credit risk by region,
profitability by card tier, and anomalies.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import load_master, savefig, banner, PROC, PALETTE


def _maybe(name, col):
    p = os.path.join(PROC, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def run():
    banner("P10 - STATIC EXECUTIVE DASHBOARD")
    m = load_master()
    seg = _maybe("client_segments.csv", "segment")
    cls = _maybe("client_classes.csv", "customer_class")
    if seg is not None:
        m = m.merge(seg[["account_id", "segment"]], on="account_id", how="left")
    if cls is not None:
        m = m.merge(cls[["account_id", "customer_class"]], on="account_id", how="left")

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.3)

    # KPI text panel
    ax = fig.add_subplot(gs[0, 0]); ax.axis("off")
    kpis = [
        ("Clients", f"{m['client_id'].nunique():,}"),
        ("Avg balance", f"{m['avg_balance'].mean():,.0f} CZK"),
        ("Loan penetration", f"{100*m['has_loan'].mean():.1f}%"),
        ("Default rate", f"{100*m.loc[m['has_loan']==1,'loan_default'].mean():.1f}%"),
        ("Card penetration", f"{100*m['has_card'].mean():.1f}%"),
    ]
    y = 0.95
    ax.text(0, y, "PORTFOLIO KPIs", fontsize=13, weight="bold"); y -= 0.18
    for k, v in kpis:
        ax.text(0, y, k, fontsize=10, color="grey")
        ax.text(1.0, y, v, fontsize=12, weight="bold", ha="right"); y -= 0.16

    # region distribution
    ax = fig.add_subplot(gs[0, 1])
    rv = m["region"].value_counts()
    ax.barh(rv.index, rv.values, color=PALETTE[0]); ax.invert_yaxis()
    ax.set_title("Clients by region")

    # balance hist
    ax = fig.add_subplot(gs[0, 2])
    ax.hist(m["avg_balance"].clip(upper=m["avg_balance"].quantile(0.99)),
            bins=30, color=PALETTE[3])
    ax.set_title("Avg balance distribution")

    # segments
    ax = fig.add_subplot(gs[1, 0])
    if "segment" in m.columns:
        sv = m["segment"].value_counts().sort_index()
        ax.bar(sv.index.astype(str), sv.values, color=PALETTE[2])
        ax.set_title("Customer segments"); ax.set_xlabel("segment")

    # classes
    ax = fig.add_subplot(gs[1, 1])
    if "customer_class" in m.columns:
        order = ["Excellent", "Good", "Regular", "Risk"]
        cv = m["customer_class"].value_counts().reindex(order).fillna(0)
        ax.bar(cv.index, cv.values, color=["#1B998B", "#2E86AB", "#F3A712", "#C5283D"])
        ax.set_title("Customer quality classes"); ax.tick_params(axis="x", rotation=20)

    # default by region
    ax = fig.add_subplot(gs[1, 2])
    loans = m[m["has_loan"] == 1]
    byreg = loans.groupby("region")["loan_default"].mean().sort_values()
    ax.barh(byreg.index, 100*byreg.values, color=PALETTE[1]); ax.invert_yaxis()
    ax.set_title("Default rate by region (%)")

    # profitability by card tier
    ax = fig.add_subplot(gs[2, 0])
    pv = m.groupby("card_type")["avg_balance"].mean().sort_values()
    ax.barh(pv.index, pv.values, color=PALETTE[5])
    ax.set_title("Avg balance by card tier")

    # services usage
    ax = fig.add_subplot(gs[2, 1])
    sv = m["n_services_used"].value_counts().sort_index()
    ax.bar(sv.index.astype(str), sv.values, color=PALETTE[6])
    ax.set_title("# services used per client")

    # financial volume by segment (proxy profitability)
    ax = fig.add_subplot(gs[2, 2])
    if "segment" in m.columns:
        fv = m.groupby("segment")["financial_volume"].mean().sort_index()
        ax.bar(fv.index.astype(str), fv.values, color=PALETTE[4])
        ax.set_title("Avg financial volume by segment")
        ax.set_xlabel("segment")

    fig.suptitle("Executive Dashboard - Bank KDD (Berka dataset)",
                 fontsize=16, weight="bold", y=0.98)
    savefig(fig, "p10_dashboard.png")
    print("   static dashboard panel saved")
    return {"figure": "p10_dashboard.png"}


if __name__ == "__main__":
    run()
