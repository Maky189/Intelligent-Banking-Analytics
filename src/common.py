"""
common.py
=========
Shared utilities for all KDD problem scripts: paths, master-table loading,
plotting style, metric helpers, and a small results registry written to
outputs/results.json so the final report can pull every number programmatically.
"""

from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PROC = os.path.join(ROOT, "data", "processed")
FIG = os.path.join(ROOT, "reports", "figures")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "figure.autolayout": True,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})
PALETTE = ["#2E86AB", "#E4572E", "#17BEBB", "#A23B72", "#F3A712",
           "#6A4C93", "#1B998B", "#C5283D", "#5B5F97", "#8A716A"]


def load_master() -> pd.DataFrame:
    p = os.path.join(PROC, "client_master.pkl")
    if not os.path.exists(p):
        raise FileNotFoundError(
            "client_master.pkl not found - run `python src/data_prep.py` first."
        )
    return pd.read_pickle(p)


def savefig(fig, name: str):
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"   figure -> reports/figures/{name}")
    return path


# --------------------------------------------------------------------------- #
# Results registry
# --------------------------------------------------------------------------- #
_RESULTS_PATH = os.path.join(OUT, "results.json")


def load_results() -> dict:
    if os.path.exists(_RESULTS_PATH):
        with open(_RESULTS_PATH) as f:
            return json.load(f)
    return {}


def save_result(section: str, payload: dict):
    """Merge a section's results into outputs/results.json."""
    res = load_results()
    res[section] = _to_jsonable(payload)
    with open(_RESULTS_PATH, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"   results['{section}'] saved")


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    return obj


def banner(title: str):
    line = "=" * 70
    print(f"\n{line}\n{title}\n{line}")
