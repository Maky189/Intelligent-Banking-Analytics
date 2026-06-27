"""
data_prep.py
============
KDD pipeline - Stages 1-4 (Selection, Pre-processing, Integration, Transformation)
for the PKDD'99 / PKDD 2000 "Berka" Czech bank dataset.

Loads the eight raw .asc tables, cleans them, and integrates everything into a
single **Client-360** master table that powers every downstream problem (P1-P10).

Reference schema (PKDD'99 Discovery Challenge):
    account  : account_id; district_id; frequency; date
    client   : client_id; birth_number; district_id
    disp     : disp_id; client_id; account_id; type            (OWNER / DISPONENT)
    card     : card_id; disp_id; type; issued                  (junior/classic/gold)
    order    : order_id; account_id; bank_to; account_to; amount; k_symbol
    loan     : loan_id; account_id; date; amount; duration; payments; status (A/B/C/D)
    trans    : trans_id; account_id; date; type; operation; amount; balance; k_symbol; bank; account
    district : A1..A16 (demographic / socio-economic indicators)

Loan status semantics:
    A = contract finished, no problems            -> GOOD (paid)
    B = contract finished, loan NOT paid           -> BAD  (defaulted)
    C = running contract, OK so far                -> GOOD (current)
    D = running contract, client in debt           -> BAD  (delinquent)
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
os.makedirs(PROC, exist_ok=True)


# --------------------------------------------------------------------------- #
# Low level helpers
# --------------------------------------------------------------------------- #
def _read_asc(name: str, **kw) -> pd.DataFrame:
    """Read a semicolon-separated Berka .asc file."""
    return pd.read_csv(os.path.join(RAW, f"{name}.asc"), sep=";", **kw)


def parse_date_yymmdd(series: pd.Series) -> pd.Series:
    """Berka stores dates as YYMMDD integers, all in the 1990s -> 19YY."""
    s = series.astype("Int64").astype(str).str.zfill(6)
    return pd.to_datetime("19" + s, format="%Y%m%d", errors="coerce")


def decode_birth_number(birth: pd.Series):
    """
    birth_number = YYMMDD where, for women, 50 is added to the month.
    Returns (gender Series, birth_date Series, age_years Series at 1999-01-01).
    """
    s = birth.astype("Int64").astype(str).str.zfill(6)
    yy = s.str[:2].astype(int)
    mm = s.str[2:4].astype(int)
    dd = s.str[4:6].astype(int)

    gender = np.where(mm > 50, "F", "M")
    real_month = np.where(mm > 50, mm - 50, mm)

    yyyy = 1900 + yy
    bd = pd.to_datetime(
        dict(year=yyyy, month=real_month, day=dd), errors="coerce"
    )
    ref = pd.Timestamp("1999-01-01")  # snapshot used throughout the project
    age = ((ref - bd).dt.days / 365.25).round(1)
    return pd.Series(gender, index=birth.index), bd, age


# --------------------------------------------------------------------------- #
# Stage 1+2 : load & clean each table
# --------------------------------------------------------------------------- #
def load_district() -> pd.DataFrame:
    cols = {
        "A1": "district_id",
        "A2": "district_name",
        "A3": "region",
        "A4": "n_inhabitants",
        "A5": "n_muni_lt499",
        "A6": "n_muni_500_1999",
        "A7": "n_muni_2000_9999",
        "A8": "n_muni_gt10000",
        "A9": "n_cities",
        "A10": "ratio_urban",
        "A11": "avg_salary",
        "A12": "unemployment_95",
        "A13": "unemployment_96",
        "A14": "entrepreneurs_per_1000",
        "A15": "crime_95",
        "A16": "crime_96",
    }
    df = _read_asc("district").rename(columns=cols)
    # A12 (unemp95) and A15 (crime95) contain '?' for one district -> NaN -> impute
    for c in ["unemployment_95", "crime_95"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["unemployment_95", "crime_95", "unemployment_96", "crime_96"]:
        df[c] = df[c].fillna(df[c].median())
    # normalise crime by population (crimes per 1000 inhabitants)
    df["crime_rate_96"] = 1000 * df["crime_96"] / df["n_inhabitants"]
    df["crime_rate_95"] = 1000 * df["crime_95"] / df["n_inhabitants"]
    return df


def load_account() -> pd.DataFrame:
    df = _read_asc("account")
    df["account_open_date"] = parse_date_yymmdd(df["date"])
    freq_map = {
        "POPLATEK MESICNE": "monthly",
        "POPLATEK TYDNE": "weekly",
        "POPLATEK PO OBRATU": "after_transaction",
    }
    df["frequency"] = df["frequency"].map(freq_map).fillna(df["frequency"])
    return df.drop(columns=["date"])


def load_client() -> pd.DataFrame:
    df = _read_asc("client")
    gender, bd, age = decode_birth_number(df["birth_number"])
    df["gender"] = gender
    df["birth_date"] = bd
    df["age"] = age
    return df.drop(columns=["birth_number"])


def load_disp() -> pd.DataFrame:
    return _read_asc("disp")


def load_card() -> pd.DataFrame:
    df = _read_asc("card")
    df["card_issued_date"] = parse_date_yymmdd(
        df["issued"].astype(str).str[:6].replace("nan", np.nan)
    )
    return df.drop(columns=["issued"]).rename(columns={"type": "card_type"})


def load_order() -> pd.DataFrame:
    df = _read_asc("order")
    df["k_symbol"] = df["k_symbol"].astype(str).str.strip().replace("", np.nan)
    return df


def load_loan() -> pd.DataFrame:
    df = _read_asc("loan")
    df["loan_date"] = parse_date_yymmdd(df["date"])
    df["loan_default"] = df["status"].map({"A": 0, "B": 1, "C": 0, "D": 1})
    df["loan_finished"] = df["status"].isin(["A", "B"]).astype(int)
    return df.drop(columns=["date"]).rename(columns={"amount": "loan_amount",
                                                     "duration": "loan_duration",
                                                     "payments": "loan_payment"})


def load_trans(nrows: int | None = None) -> pd.DataFrame:
    df = _read_asc("trans", nrows=nrows, low_memory=False)
    df["trans_date"] = parse_date_yymmdd(df["date"])
    type_map = {"PRIJEM": "credit", "VYDAJ": "withdrawal", "VYBER": "withdrawal"}
    df["type"] = df["type"].map(type_map).fillna(df["type"])
    op_map = {
        "VYBER KARTOU": "card_withdrawal",
        "VKLAD": "cash_credit",
        "PREVOD Z UCTU": "collection_from_bank",
        "VYBER": "cash_withdrawal",
        "PREVOD NA UCET": "remittance_to_bank",
    }
    df["operation"] = df["operation"].map(op_map).fillna(df["operation"])
    ksym_map = {
        "POJISTNE": "insurance",
        "SLUZBY": "statement_payment",
        "UROK": "interest_credited",
        "SANKC. UROK": "sanction_interest",
        "SIPO": "household_payment",
        "DUCHOD": "pension",
        "UVER": "loan_payment",
    }
    df["k_symbol"] = (df["k_symbol"].astype(str).str.strip()
                      .replace("", np.nan).map(ksym_map).fillna(df["k_symbol"]))
    return df.drop(columns=["date"])


# --------------------------------------------------------------------------- #
# Stage 3+4 : integration & feature engineering -> Client 360
# --------------------------------------------------------------------------- #
def aggregate_transactions(trans: pd.DataFrame) -> pd.DataFrame:
    """Per-account transactional features."""
    trans = trans.sort_values(["account_id", "trans_date", "trans_id"])
    g = trans.groupby("account_id")
    span_days = (g["trans_date"].max() - g["trans_date"].min()).dt.days.clip(lower=1)

    credits = trans[trans["type"] == "credit"].groupby("account_id")["amount"]
    debits = trans[trans["type"] == "withdrawal"].groupby("account_id")["amount"]

    # last_balance = balance of the chronologically last transaction per account
    last_balance = g["balance"].last()

    feat = pd.DataFrame({
        "n_transactions": g.size(),
        "avg_balance": g["balance"].mean(),
        "min_balance": g["balance"].min(),
        "max_balance": g["balance"].max(),
        "std_balance": g["balance"].std(),
        "last_balance": last_balance,
        "total_credit": credits.sum(),
        "total_debit": debits.sum(),
        "avg_trans_amount": g["amount"].mean(),
        "n_credit": credits.count(),
        "n_debit": debits.count(),
        "trans_span_days": span_days,
    })
    feat["financial_volume"] = feat["total_credit"].fillna(0) + feat["total_debit"].fillna(0)
    feat["monthly_trans_freq"] = feat["n_transactions"] / (feat["trans_span_days"] / 30.0)
    feat["net_cashflow"] = feat["total_credit"].fillna(0) - feat["total_debit"].fillna(0)
    # share of card-based withdrawals (proxy for card usage intensity)
    card_ops = (trans["operation"] == "card_withdrawal").groupby(trans["account_id"]).sum()
    feat["n_card_ops"] = card_ops
    return feat.reset_index()


def build_master(nrows_trans: int | None = None) -> pd.DataFrame:
    """
    Build the Client-360 master table.
    Grain = one row per (client, account) disposition of type OWNER
    (the account holder), enriched with all behavioural + socio-economic features.
    """
    district = load_district()
    account = load_account()
    client = load_client()
    disp = load_disp()
    card = load_card()
    order = load_order()
    loan = load_loan()
    trans = load_trans(nrows=nrows_trans)

    # --- account-level aggregates ---------------------------------------- #
    trans_feat = aggregate_transactions(trans)

    order_feat = order.groupby("account_id").agg(
        n_orders=("order_id", "size"),
        total_order_amount=("amount", "sum"),
    ).reset_index()
    # service usage from order k_symbols
    order_pivot = (order.assign(v=1)
                   .pivot_table(index="account_id", columns="k_symbol",
                                values="v", aggfunc="sum", fill_value=0))
    order_pivot.columns = [f"order_{c}" for c in order_pivot.columns]
    order_pivot = order_pivot.reset_index()

    loan_feat = loan[["account_id", "loan_id", "loan_amount", "loan_duration",
                      "loan_payment", "status", "loan_default", "loan_finished",
                      "loan_date"]].copy()

    # --- dispositions: owners drive the client-account grain ------------- #
    owners = disp[disp["type"] == "OWNER"].copy()
    n_disp = disp.groupby("account_id")["disp_id"].size().rename("n_dispositions")

    # cards are attached to a disposition
    card_by_disp = card.groupby("disp_id").agg(
        n_cards=("card_id", "size"),
        card_type=("card_type", lambda s: s.sort_values().iloc[-1]),  # best card
    ).reset_index()

    # --- assemble ---------------------------------------------------------- #
    m = owners.merge(client, on="client_id", how="left", suffixes=("", "_client"))
    m = m.merge(account, on="account_id", how="left", suffixes=("", "_acc"))
    # district of the account
    m = m.merge(district, on="district_id", how="left")
    m = m.merge(card_by_disp, on="disp_id", how="left")
    m = m.merge(n_disp, on="account_id", how="left")
    m = m.merge(trans_feat, on="account_id", how="left")
    m = m.merge(order_feat, on="account_id", how="left")
    m = m.merge(order_pivot, on="account_id", how="left")
    m = m.merge(loan_feat, on="account_id", how="left")

    # --- derived attributes (Stage 4: transformation) -------------------- #
    m["has_card"] = m["n_cards"].notna().astype(int)
    m["n_cards"] = m["n_cards"].fillna(0).astype(int)
    m["card_type"] = m["card_type"].fillna("none")
    m["has_loan"] = m["loan_id"].notna().astype(int)
    m["account_age_days"] = (pd.Timestamp("1999-01-01") - m["account_open_date"]).dt.days
    m["loan_to_income"] = m["loan_amount"] / m["avg_salary"].replace(0, np.nan)
    m["payment_to_balance"] = m["loan_payment"] / m["avg_balance"].replace(0, np.nan)
    m["credit_debit_ratio"] = m["total_credit"] / m["total_debit"].replace(0, np.nan)

    order_cols = [c for c in m.columns if c.startswith("order_")]
    for c in order_cols:
        m[c] = m[c].fillna(0)
    m["n_services_used"] = (m[order_cols] > 0).sum(axis=1)

    # tidy numeric NaNs that mean "no activity"
    zero_fill = ["n_transactions", "n_orders", "total_order_amount", "n_card_ops",
                 "financial_volume", "n_credit", "n_debit"]
    for c in zero_fill:
        if c in m.columns:
            m[c] = m[c].fillna(0)

    m["age_band"] = pd.cut(m["age"], [0, 25, 35, 45, 55, 65, 200],
                           labels=["<25", "25-35", "35-45", "45-55", "55-65", "65+"])
    return m


# --------------------------------------------------------------------------- #
# Credit-scoring base: PRE-LOAN features only (avoids target leakage)
# --------------------------------------------------------------------------- #
def build_loan_scoring_table(nrows_trans: int | None = None) -> pd.DataFrame:
    """
    One row per loan, with predictors known **at loan-application time**:
    transaction behaviour strictly BEFORE loan_date, account tenure at that date,
    client demographics, district socio-economics and the loan terms themselves.
    This removes the leakage where a defaulted (status D) account is trivially
    identified by its post-loan negative balance.
    """
    loan = load_loan()
    account = load_account()
    client = load_client()
    district = load_district()
    disp = load_disp()
    card = load_card()
    order = load_order()
    trans = load_trans(nrows=nrows_trans)

    # owner client per account
    owners = disp[disp["type"] == "OWNER"][["account_id", "client_id", "disp_id"]]
    base = loan.merge(owners, on="account_id", how="left")
    base = base.merge(account, on="account_id", how="left")
    base = base.merge(client, on="client_id", how="left", suffixes=("", "_cli"))
    base = base.merge(district, on="district_id", how="left")

    # pre-loan transaction aggregates
    t = trans.merge(loan[["account_id", "loan_date"]], on="account_id", how="inner")
    pre = t[t["trans_date"] < t["loan_date"]].copy()
    g = pre.groupby("account_id")
    span = (g["trans_date"].max() - g["trans_date"].min()).dt.days.clip(lower=1)
    cred = pre[pre["type"] == "credit"].groupby("account_id")["amount"]
    deb = pre[pre["type"] == "withdrawal"].groupby("account_id")["amount"]
    pre_feat = pd.DataFrame({
        "pre_n_trans": g.size(),
        "pre_avg_balance": g["balance"].mean(),
        "pre_min_balance": g["balance"].min(),
        "pre_std_balance": g["balance"].std(),
        "pre_total_credit": cred.sum(),
        "pre_total_debit": deb.sum(),
        "pre_avg_trans_amount": g["amount"].mean(),
        "pre_span_days": span,
    })
    pre_feat["pre_monthly_freq"] = pre_feat["pre_n_trans"] / (pre_feat["pre_span_days"] / 30.0)
    pre_feat["pre_net_cashflow"] = (pre_feat["pre_total_credit"].fillna(0)
                                    - pre_feat["pre_total_debit"].fillna(0))
    pre_feat["pre_credit_debit_ratio"] = (pre_feat["pre_total_credit"]
                                          / pre_feat["pre_total_debit"].replace(0, np.nan))
    base = base.merge(pre_feat.reset_index(), on="account_id", how="left")

    # cards / orders opened before the loan
    card_acc = card.merge(disp[["disp_id", "account_id"]], on="disp_id", how="left")
    card_acc = card_acc.merge(loan[["account_id", "loan_date"]], on="account_id", how="left")
    pre_card = (card_acc[card_acc["card_issued_date"] < card_acc["loan_date"]]
                .groupby("account_id").size().rename("pre_n_cards"))
    base = base.merge(pre_card, on="account_id", how="left")
    base["pre_n_cards"] = base["pre_n_cards"].fillna(0)
    base["pre_has_card"] = (base["pre_n_cards"] > 0).astype(int)

    order_feat = order.groupby("account_id").agg(
        n_orders=("order_id", "size"),
        total_order_amount=("amount", "sum")).reset_index()
    base = base.merge(order_feat, on="account_id", how="left")
    base["n_orders"] = base["n_orders"].fillna(0)

    # tenure (days of account history before the loan)
    base["account_age_at_loan"] = (base["loan_date"] - base["account_open_date"]).dt.days
    # demographics
    base["age_at_loan"] = ((base["loan_date"] - base["birth_date"]).dt.days / 365.25)

    return base


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("Building Client-360 master table ...")
    master = build_master()
    out = os.path.join(PROC, "client_master.pkl")
    master.to_pickle(out)
    master.to_csv(os.path.join(PROC, "client_master.csv"), index=False)
    print(f"  rows={len(master):,}  cols={master.shape[1]}")
    print(f"  saved -> {out}")
    print("  loan rows (credit-scoring base):", int(master['has_loan'].sum()))
    print("  clients with cards:", int(master['has_card'].sum()))
