"""
P7 - Discovery of Hidden Patterns (Association Rule Mining).
Transactional-style encoding of each client into discrete "items" (card tier,
balance band, loan/default flags, service usage, region, risk) and mining with
both Apriori and FP-Growth. Answers the assignment's example questions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

from common import load_master, savefig, save_result, banner, PALETTE


def itemize(m: pd.DataFrame) -> pd.DataFrame:
    bal_band = pd.qcut(m["avg_balance"], 3, labels=["bal_low", "bal_med", "bal_high"])
    vol_band = pd.qcut(m["financial_volume"].rank(method="first"), 3,
                       labels=["vol_low", "vol_med", "vol_high"])
    age_band = m["age_band"].astype(str).radd("age_")

    out = pd.get_dummies(m["card_type"].astype(str).radd("card_")).astype(bool)
    out = out.join(pd.get_dummies(bal_band.astype(str)))
    out = out.join(pd.get_dummies(vol_band.astype(str)))
    out = out.join(pd.get_dummies(age_band))
    out = out.join(pd.get_dummies(m["region"].astype(str).radd("region_")))
    out = out.join(pd.get_dummies(m["frequency"].astype(str).radd("freq_")))
    out["has_loan"] = m["has_loan"].astype(bool)
    out["defaulted"] = (m["loan_default"] == 1).fillna(False)
    out["good_loan"] = ((m["has_loan"] == 1) & (m["loan_default"] == 0)).astype(bool)
    out["has_card"] = m["has_card"].astype(bool)
    out["uses_orders"] = (m["n_orders"] > 0)
    out["multi_service"] = (m["n_services_used"] >= 2)
    out["high_activity"] = (m["monthly_trans_freq"] > m["monthly_trans_freq"].median())
    return out.astype(bool)


def run():
    banner("P7 - ASSOCIATION RULE MINING")
    m = load_master()
    basket = itemize(m)
    print(f"   transactions={len(basket)}  items={basket.shape[1]}")

    freq_ap = apriori(basket, min_support=0.05, use_colnames=True)
    freq_fp = fpgrowth(basket, min_support=0.05, use_colnames=True)
    print(f"   frequent itemsets: apriori={len(freq_ap)}  fpgrowth={len(freq_fp)}")

    rules = association_rules(freq_fp, metric="confidence", min_threshold=0.3)
    rules = rules[(rules["lift"] > 1.05) & (rules["support"] > 0.03)].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    rules = rules.sort_values("lift", ascending=False)
    top = rules.head(25)[["antecedents", "consequents", "support",
                          "confidence", "lift"]].round(3)
    top.to_csv("../outputs/p7_top_rules.csv", index=False)
    print(top.head(12).to_string(index=False))

    # Direct lift for the assignment's specific questions (computed from the
    # basket regardless of global support thresholds, so rare items still report).
    def direct_lift(ante_col, cons_col):
        a = basket[ante_col]; c = basket[cons_col]
        pa, pc = a.mean(), c.mean()
        if pa == 0 or pc == 0:
            return None
        conf = (a & c).mean() / pa
        return {"support": round(float((a & c).mean()), 4),
                "confidence": round(float(conf), 3),
                "lift": round(float(conf / pc), 3)}

    questions = {}
    if "card_gold" in basket.columns:
        questions["gold_card_to_loan"] = direct_lift("card_gold", "has_loan")
    questions["high_balance_to_multiservice"] = direct_lift("bal_high", "multi_service")
    # region with the strongest association to default
    reg_cols = [c for c in basket.columns if c.startswith("region_")]
    reg_lifts = {c: direct_lift(c, "defaulted") for c in reg_cols}
    reg_lifts = {k: v for k, v in reg_lifts.items() if v}
    if reg_lifts:
        worst = max(reg_lifts, key=lambda k: reg_lifts[k]["lift"])
        questions["region_to_default_top"] = {worst: reg_lifts[worst]}

    # ---- scatter support vs confidence colored by lift ------------------ #
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"],
                    cmap="viridis", s=30, alpha=0.8)
    ax.set_xlabel("support"); ax.set_ylabel("confidence")
    ax.set_title("P7 - association rules (color = lift)")
    fig.colorbar(sc, label="lift")
    savefig(fig, "p7_rules_scatter.png")

    # ---- top rules by lift bar ------------------------------------------ #
    fig, ax = plt.subplots(figsize=(9, 5))
    tb = rules.head(10).iloc[::-1]
    labels = (tb["antecedents"] + "  =>  " + tb["consequents"]).str.slice(0, 48)
    ax.barh(labels, tb["lift"], color=PALETTE[0])
    ax.set_title("P7 - top-10 rules by lift"); ax.set_xlabel("lift")
    savefig(fig, "p7_top_rules.png")

    res = {
        "n_frequent_itemsets_apriori": int(len(freq_ap)),
        "n_frequent_itemsets_fpgrowth": int(len(freq_fp)),
        "n_rules": int(len(rules)),
        "question_answers": questions,
        "top_rules": top.head(15).to_dict(orient="records"),
    }
    save_result("p7_association", res)
    return res


if __name__ == "__main__":
    run()
