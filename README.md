# Intelligent Banking Analytics — KDD & Machine Learning (PKDD'99 / PKDD 2000)

Knowledge Discovery in Databases (KDD) project on the Czech **Berka** financial
dataset (PKDD'99 Discovery Challenge, reused in PKDD 2000). It builds a unified
**Client-360** view from 8 relational tables and solves the 10 assignment
problems plus the extra cross-base challenge, ending in an interactive executive
dashboard and a detailed report.

> **The two "bases".** PKDD'99 and PKDD 2000 share the *same* underlying database.
> The "compare the two bases" challenge is therefore implemented as a **temporal
> split** (accounts opened before/after the median open date) — see `extra_temporal.py`.

## Results at a glance

| Problem | Technique(s) | Headline result |
|---|---|---|
| P1 Client 360 | Integration + feature engineering | 4,500 client-accounts, 69 attributes |
| P2 Segmentation | K-Means / Hierarchical / DBSCAN / SOM | 4 actionable segments; profitability & risk profiled |
| P3 Classification | RandomForest / XGBoost / SVM / NeuralNet | 4-class quality model, ~0.95 macro-F1 |
| P4 Credit scoring | LogReg / RF / XGBoost (leakage-free) | ROC-AUC ≈ 0.92 (5-fold CV) |
| P5 Anomaly detection | IsolationForest / LOF / PCA-recon | consensus account anomalies + txn outliers |
| P6 Forecasting | Linear / RF / GradientBoosting | avg-balance R² ≈ 0.75 |
| P7 Association rules | Apriori / FP-Growth | high-balance ⇒ multi-service (lift > 1.3) |
| P8 Geo / socio-economic | District-level correlations | salary↑ ⇒ balances/cards↑ |
| P9 Recommendation | Propensity (LogReg) + rules | loan-propensity AUC ≈ 0.93 |
| P10 Dashboard | Streamlit + static panel | interactive KPIs & risk views |
| Extra | Temporal split comparison | models generalise across periods |

*(Exact numbers are written to `outputs/results.json` and rendered into the report.)*

## Project layout

```
banco-kdd/
├── data/
│   ├── raw/                # 8 Berka .asc tables (downloaded)
│   └── processed/          # client_master + per-client scores/labels
├── src/
│   ├── data_prep.py        # Stages 1–4: load, clean, integrate, transform
│   ├── common.py           # shared helpers (paths, plotting, results registry)
│   ├── p1_profile.py … p10_dashboard_static.py
│   ├── extra_temporal.py   # PKDD'99 vs PKDD 2000 comparison
│   ├── app.py              # Streamlit dashboard (Problem 10)
│   ├── run_all.py          # run the whole pipeline
│   ├── make_report.py      # build reports/REPORT.md from results.json
│   └── make_notebook.py    # build notebooks/bank_kdd.ipynb
├── notebooks/bank_kdd.ipynb
├── reports/REPORT.md + figures/*.png
├── outputs/results.json + supporting CSVs
└── requirements.txt
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/data_prep.py     # build the Client-360 master table
python src/run_all.py       # P1..P10 + extra → figures + outputs/results.json
python src/make_report.py   # regenerate reports/REPORT.md
python src/make_notebook.py # regenerate the master notebook
streamlit run src/app.py    # launch the interactive dashboard
```

## Data

The 8 tables (`account, client, disp, card, order, loan, trans, district`) come
from the PKDD'99 Discovery Challenge. The raw data is **not committed** (the
`trans` table alone is ~66 MB); fetch it after cloning with:

```bash
python src/download_data.py   # downloads all 8 .asc tables into data/raw/
python src/data_prep.py       # then rebuild the master table
```

The small processed tables in `data/processed/` *are* committed, so the notebook
and dashboard work immediately after cloning without re-downloading.

## Methodology notes

- **Dates** are stored as `YYMMDD` (1990s) and decoded accordingly; **gender** is
  recovered from `birth_number` (month + 50 ⇒ female).
- **Loan status** maps to default: `A,C → good`, `B,D → bad`.
- **Credit scoring is leakage-free**: it uses only behaviour *before* each loan's
  date (post-loan balances would trivially reveal status-D defaults).
- Numbers in the report are pulled programmatically from `outputs/results.json`,
  so the report always matches the last pipeline run.
