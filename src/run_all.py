"""
run_all.py - execute the full KDD pipeline end to end.
Builds the master table (if missing) and runs P1..P10 + the extra challenge,
writing all figures to reports/figures and all numbers to outputs/results.json.
"""
from __future__ import annotations

import os
import time
import traceback

from common import banner, ROOT, PROC


def ensure_master():
    if not os.path.exists(os.path.join(PROC, "client_master.pkl")):
        banner("Building master table (data_prep)")
        import data_prep
        m = data_prep.build_master()
        m.to_pickle(os.path.join(PROC, "client_master.pkl"))
        m.to_csv(os.path.join(PROC, "client_master.csv"), index=False)


STEPS = [
    ("P1  Client 360 profile", "p1_profile"),
    ("P2  Segmentation", "p2_segmentation"),
    ("P3  Classification", "p3_classification"),
    ("P4  Credit scoring", "p4_credit_scoring"),
    ("P5  Anomaly detection", "p5_anomaly"),
    ("P6  Forecasting", "p6_forecast"),
    ("P7  Association rules", "p7_association"),
    ("P8  Geographic analysis", "p8_geographic"),
    ("P9  Recommendation", "p9_recommendation"),
    ("P10 Executive dashboard (static)", "p10_dashboard_static"),
    ("Extra  Temporal comparison", "extra_temporal"),
]


def main():
    ensure_master()
    results = {}
    for title, mod_name in STEPS:
        banner(f"RUNNING {title}")
        t0 = time.time()
        try:
            mod = __import__(mod_name)
            results[mod_name] = mod.run()
            print(f"   OK ({time.time()-t0:.1f}s)")
        except Exception:
            print(f"   FAILED:\n{traceback.format_exc()}")
    banner("ALL DONE")
    print("Figures  -> reports/figures/")
    print("Results  -> outputs/results.json")


if __name__ == "__main__":
    main()
