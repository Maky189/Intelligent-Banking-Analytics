"""
make_notebook.py - assemble notebooks/bank_kdd.ipynb.
Creates a narrative master notebook that runs the whole KDD pipeline problem by
problem, importing the same `src` modules used by run_all.py (single source of
truth, no duplicated logic).
"""
from __future__ import annotations

import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
NB = os.path.join(ROOT, "notebooks", "bank_kdd.ipynb")


def md(s): return nbf.v4.new_markdown_cell(s)
def code(s): return nbf.v4.new_code_cell(s)


def build():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(md(
        "# Knowledge Discovery in Banking Databases — PKDD'99 / PKDD 2000\n"
        "## Intelligent Banking Analytics (KDD & Machine Learning)\n\n"
        "This master notebook runs the full pipeline on the Czech **Berka** financial "
        "dataset. Each section maps to one problem from the assignment and reuses the "
        "modules in `../src` (the same code executed by `run_all.py`).\n\n"
        "**Pipeline:** Selection → Pre-processing → Integration → Transformation → "
        "Data Mining → Evaluation → Interpretation."))

    cells.append(code(
        "import sys, os\n"
        "sys.path.insert(0, os.path.abspath('../src'))\n"
        "import warnings; warnings.filterwarnings('ignore')\n"
        "import pandas as pd, numpy as np\n"
        "from IPython.display import Image, display\n"
        "FIG = '../reports/figures'\n"
        "def show(name): display(Image(filename=os.path.join(FIG, name)))"))

    cells.append(md("## Stage 1-4 — Build the Client-360 master table"))
    cells.append(code(
        "import data_prep\n"
        "master = data_prep.build_master()\n"
        "master.to_pickle('../data/processed/client_master.pkl')\n"
        "print(master.shape)\n"
        "master.head()"))

    sections = [
        ("Problem 1 — Client 360 Profile", "p1_profile",
         ["p1_overview.png", "p1_products.png"]),
        ("Problem 2 — Customer Segmentation", "p2_segmentation",
         ["p2_kmeans_selection.png", "p2_segments_pca.png", "p2_segment_economics.png"]),
        ("Problem 3 — Customer Classification", "p3_classification",
         ["p3_model_comparison.png", "p3_confusion.png", "p3_feature_importance.png"]),
        ("Problem 4 — Credit Scoring", "p4_credit_scoring",
         ["p4_roc.png", "p4_confusion_scores.png"]),
        ("Problem 5 — Fraud & Anomaly Detection", "p5_anomaly",
         ["p5_account_anomalies.png", "p5_txn_zscore.png"]),
        ("Problem 6 — Financial Forecasting", "p6_forecast",
         ["p6_forecast.png", "p6_value_drivers.png"]),
        ("Problem 7 — Association Rules", "p7_association",
         ["p7_rules_scatter.png", "p7_top_rules.png"]),
        ("Problem 8 — Geographic & Socio-economic Analysis", "p8_geographic",
         ["p8_correlation.png", "p8_relationships.png"]),
        ("Problem 9 — Recommendation System", "p9_recommendation",
         ["p9_recommendations.png", "p9_propensity.png"]),
        ("Problem 10 — Executive Dashboard", "p10_dashboard_static",
         ["p10_dashboard.png"]),
        ("Extra — PKDD'99 vs PKDD 2000", "extra_temporal",
         ["extra_base_comparison.png"]),
    ]
    for title, mod, figs in sections:
        cells.append(md(f"## {title}"))
        cells.append(code(f"import {mod}\nres = {mod}.run()\nres"))
        cells.append(code("\n".join(f"show('{f}')" for f in figs)))

    cells.append(md(
        "## Interpretation & Recommendations\n"
        "See `../reports/REPORT.md` for the full written analysis, the answers to the "
        "seven research questions and the five practical recommendations for the bank. "
        "Regenerate it with:"))
    cells.append(code("import make_report; make_report.build()"))

    nb["cells"] = cells
    os.makedirs(os.path.dirname(NB), exist_ok=True)
    with open(NB, "w") as f:
        nbf.write(nb, f)
    print(f"notebook -> {NB}")


if __name__ == "__main__":
    build()
