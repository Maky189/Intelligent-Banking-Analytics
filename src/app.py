"""
P10 - Executive Dashboard (Streamlit).
Run with:  streamlit run src/app.py
Interactive KPIs, segmentation, credit risk, profitability and anomaly views
built on the processed Client-360 outputs.
"""
from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")

st.set_page_config(page_title="Bank KDD - Executive Dashboard", layout="wide")


@st.cache_data
def load():
    m = pd.read_pickle(os.path.join(PROC, "client_master.pkl"))
    for name, col in [("client_segments.csv", "segment"),
                      ("client_classes.csv", "customer_class"),
                      ("account_anomalies.csv", "anomaly_votes")]:
        p = os.path.join(PROC, name)
        if os.path.exists(p):
            extra = pd.read_csv(p)
            keep = ["account_id"] + [c for c in extra.columns
                                     if c not in m.columns and c != "client_id"]
            m = m.merge(extra[keep], on="account_id", how="left")
    return m


def results():
    p = os.path.join(OUT, "results.json")
    return json.load(open(p)) if os.path.exists(p) else {}


m = load()
res = results()

st.title("🏦 Bank KDD - Executive Dashboard")
st.caption("PKDD'99 / PKDD 2000 (Berka) financial dataset · Knowledge Discovery & Machine Learning")

# ----------------------------- filters ------------------------------------ #
with st.sidebar:
    st.header("Filters")
    regions = st.multiselect("Region", sorted(m["region"].dropna().unique()),
                             default=list(sorted(m["region"].dropna().unique())))
    genders = st.multiselect("Gender", ["M", "F"], default=["M", "F"])
    only_loans = st.checkbox("Only clients with a loan", value=False)

f = m[m["region"].isin(regions) & m["gender"].isin(genders)]
if only_loans:
    f = f[f["has_loan"] == 1]

# ----------------------------- KPIs --------------------------------------- #
c = st.columns(5)
c[0].metric("Clients", f"{f['client_id'].nunique():,}")
c[1].metric("Avg balance", f"{f['avg_balance'].mean():,.0f} CZK")
c[2].metric("Loan penetration", f"{100*f['has_loan'].mean():.1f}%")
default_rate = f.loc[f['has_loan'] == 1, 'loan_default'].mean()
c[3].metric("Default rate", f"{100*(default_rate or 0):.1f}%")
c[4].metric("Card penetration", f"{100*f['has_card'].mean():.1f}%")

st.divider()
left, right = st.columns(2)

# --------------------- distribution / segmentation ------------------------ #
with left:
    st.subheader("Client distribution by region")
    rv = f["region"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(rv.index, rv.values, color="#2E86AB"); ax.invert_yaxis()
    st.pyplot(fig)

    if "segment" in f.columns:
        st.subheader("Segments")
        sv = f["segment"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(sv.index.astype(str), sv.values, color="#17BEBB")
        ax.set_xlabel("segment")
        st.pyplot(fig)

with right:
    st.subheader("Balance distribution")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(f["avg_balance"].clip(upper=f["avg_balance"].quantile(0.99)),
            bins=30, color="#A23B72")
    st.pyplot(fig)

    if "customer_class" in f.columns:
        st.subheader("Customer quality classes")
        order = ["Excellent", "Good", "Regular", "Risk"]
        cv = f["customer_class"].value_counts().reindex(order).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(cv.index, cv.values, color=["#1B998B", "#2E86AB", "#F3A712", "#C5283D"])
        st.pyplot(fig)

st.divider()

# --------------------------- credit risk ---------------------------------- #
st.subheader("Credit risk & profitability")
cc = st.columns(2)
with cc[0]:
    loans = f[f["has_loan"] == 1]
    if len(loans):
        byreg = loans.groupby("region")["loan_default"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(byreg.index, 100*byreg.values, color="#E4572E")
        ax.set_xlabel("default rate (%)"); ax.invert_yaxis()
        st.pyplot(fig)
    if res.get("p4_credit_scoring"):
        st.caption("Best credit-scoring model: "
                   f"**{res['p4_credit_scoring']['best_model']}** · "
                   f"CV AUC = {res['p4_credit_scoring'].get('cv_auc_mean','-')}")
with cc[1]:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    pv = f.groupby("card_type")["avg_balance"].mean().sort_values()
    ax.barh(pv.index, pv.values, color="#6A4C93")
    ax.set_xlabel("avg balance by card tier")
    st.pyplot(fig)

# ----------------------------- anomalies ---------------------------------- #
if "anomaly_votes" in f.columns:
    st.divider()
    st.subheader("Anomaly detection")
    n_anom = int((f["anomaly_votes"] >= 2).sum())
    st.write(f"Consensus anomalies (>=2 detectors): **{n_anom}** clients")
    show = f[f["anomaly_votes"] >= 2][
        ["client_id", "account_id", "region", "avg_balance", "n_transactions",
         "financial_volume", "anomaly_votes"]].sort_values(
        "financial_volume", ascending=False).head(25)
    st.dataframe(show, use_container_width=True)

st.caption("Generated by the KDD pipeline · src/run_all.py")
