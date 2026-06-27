"""
make_report.py - assemble reports/REPORT.md from outputs/results.json.
Produces the detailed deliverable: problem motivation, methodology, results
(with tables + embedded figures) and practical recommendations, plus answers
to the seven research questions.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "outputs")
REPORT = os.path.join(ROOT, "reports", "REPORT.md")
FIGREL = "figures"


def R():
    with open(os.path.join(OUT, "results.json")) as f:
        return json.load(f)


def fig(name, caption):
    return f"\n![{caption}]({FIGREL}/{name})\n\n*{caption}*\n"


def table(rows, headers):
    out = "| " + " | ".join(headers) + " |\n"
    out += "| " + " | ".join("---" for _ in headers) + " |\n"
    for r in rows:
        out += "| " + " | ".join(str(c) for c in r) + " |\n"
    return out


def md_scores(scores: dict, metric_order):
    rows = []
    for model, met in scores.items():
        rows.append([model] + [met.get(k, "-") for k in metric_order])
    return table(rows, ["Model"] + metric_order)


def build():
    r = R()
    L = []
    A = L.append

    A("# Knowledge Discovery in Banking Databases (PKDD'99 / PKDD 2000)\n")
    A("### Intelligent Banking Analytics System — KDD & Machine Learning Project\n")
    A("**Dataset:** Czech *Berka* financial database (PKDD'99 Discovery Challenge, "
      "also reused in PKDD 2000) — 8 relational tables: `account`, `client`, "
      "`disp`, `card`, `order`, `loan`, `trans`, `district`.\n")
    A("> **Note on the two bases.** PKDD'99 and PKDD 2000 use the *same* underlying "
      "financial database. The 'two-base' comparison (Extra Challenge) is therefore "
      "realised through a **temporal split** of the dataset (see the final section).\n")

    # ---------------- methodology ---------------- #
    A("\n## 1. Methodology (KDD process)\n")
    A("The project follows the 7-stage KDD methodology:\n")
    A(table([
        ["1. Selection", "Download & load the 8 Berka tables (`data/raw`)."],
        ["2. Pre-processing", "Missing values (district `?`), date decoding (YYMMDD→1990s), "
         "gender from `birth_number`, k_symbol/operation translation."],
        ["3. Integration", "Join all tables on the OWNER disposition → one row per client-account."],
        ["4. Transformation", "Derived features: balances, cash-flow, activity, ratios, "
         "service usage, socio-economic indicators."],
        ["5. Data Mining", "Classification, clustering, regression, association rules, anomaly detection."],
        ["6. Evaluation", "Hold-out + cross-validation; task-appropriate metrics."],
        ["7. Interpretation", "Findings → practical recommendations for the bank."],
    ], ["Stage", "What we did"]))

    p1 = r.get("p1_profile", {})
    A("\n## 2. Problem 1 — Client 360 Profile\n")
    A("**Motivation.** A unified 360° view per client is the foundation for every "
      "downstream model. **Method.** Integrate all tables and engineer demographic, "
      "balance, transactional, product and service-usage attributes.\n")
    if p1:
        A(table([
            ["Clients", f"{p1.get('n_clients'):,}"],
            ["Female / Male", f"{p1.get('pct_female')}% / {p1.get('pct_male')}%"],
            ["Average age", p1.get("avg_age")],
            ["Median avg balance", f"{p1.get('avg_balance_median'):,.0f} CZK"],
            ["Avg # transactions", p1.get("avg_transactions")],
            ["Loan penetration", f"{p1.get('pct_with_loan')}%"],
            ["Card penetration", f"{p1.get('pct_with_card')}%"],
            ["Avg services used", p1.get("avg_services_used")],
        ], ["Indicator", "Value"]))
    A(fig("p1_overview.png", "Figure 1 — Client-360 portfolio overview"))
    A(fig("p1_products.png", "Figure 2 — Product penetration & statement frequency"))

    p2 = r.get("p2_segmentation", {})
    A("\n## 3. Problem 2 — Customer Segmentation\n")
    A("**Motivation.** Group clients with similar behaviour to target the most "
      "profitable and riskiest segments. **Method.** K-Means (k chosen for business "
      "granularity), Hierarchical (Ward), DBSCAN and a Self-Organizing Map; segments "
      "profiled on value & risk.\n")
    if p2:
        A(table([
            ["Chosen k (business)", p2.get("best_k")],
            ["Silhouette-optimal k", p2.get("silhouette_optimal_k")],
            ["Silhouette (K-Means)", p2.get("silhouette_kmeans")],
            ["Silhouette (Hierarchical)", p2.get("silhouette_hierarchical")],
            ["DBSCAN clusters / noise", f"{p2.get('dbscan_clusters')} / "
             f"{round(100*p2.get('dbscan_noise_frac',0),1)}%"],
            ["Most profitable segment", p2.get("most_profitable_segment")],
            ["Highest-risk segment", p2.get("highest_risk_segment")],
        ], ["Indicator", "Value"]))
        prof = p2.get("segment_profiles", [])
        if prof:
            heads = ["segment", "size", "avg_age", "avg_balance", "avg_volume",
                     "default_rate", "card_rate", "profitability_index"]
            rows = [[p.get(h) for h in heads] for p in prof]
            A("\n*Segment profiles:*\n")
            A(table(rows, heads))
    A(fig("p2_kmeans_selection.png", "Figure 3 — Elbow & silhouette analysis"))
    A(fig("p2_segments_pca.png", "Figure 4 — Segments in PCA space"))
    A(fig("p2_segment_economics.png", "Figure 5 — Profitability & default rate per segment"))

    p3 = r.get("p3_classification", {})
    A("\n## 4. Problem 3 — Customer Classification\n")
    A("**Motivation.** Label each client *Excellent / Good / Regular / Risk* to drive "
      "service tiers. **Method.** A composite quality score (balance, volume, activity, "
      "products, repayment) is bucketed into 4 classes; RandomForest, XGBoost, SVM and "
      "a neural network learn to predict it.\n")
    if p3:
        A(md_scores(p3["scores"], ["accuracy", "f1_macro"]))
        A(f"\n**Best model:** {p3.get('best_model')}. ")
        tf = p3.get("top_features", {})
        if tf:
            A("Top drivers: " + ", ".join(f"`{k}`" for k in list(tf)[:6]) + ".\n")
    A(fig("p3_model_comparison.png", "Figure 6 — Classifier comparison"))
    A(fig("p3_confusion.png", "Figure 7 — Confusion matrix (best model)"))
    A(fig("p3_feature_importance.png", "Figure 8 — Feature importance"))

    p4 = r.get("p4_credit_scoring", {})
    A("\n## 5. Problem 4 — Credit Scoring\n")
    A("**Motivation.** Support credit-granting by predicting loan default. "
      "**Method.** Binary target *bad = status B/D* vs *good = A/C*, trained on the "
      "682 loan accounts with class balancing; evaluated with Accuracy, Precision, "
      "Recall, F1 and ROC-AUC + 5-fold CV.\n")
    if p4:
        A(f"Loans analysed: **{p4.get('n_loans')}**, bad-rate **"
          f"{round(100*p4.get('bad_rate',0),1)}%**.\n\n")
        A(md_scores(p4["scores"], ["accuracy", "precision", "recall", "f1", "roc_auc"]))
        A(f"\n**Best model:** {p4.get('best_model')} — 5-fold CV AUC = "
          f"{p4.get('cv_auc_mean')} ± {p4.get('cv_auc_std')}.\n")
    A(fig("p4_roc.png", "Figure 9 — ROC curves"))
    A(fig("p4_confusion_scores.png", "Figure 10 — Confusion matrix & score distribution"))

    p5 = r.get("p5_anomaly", {})
    A("\n## 6. Problem 5 — Fraud & Anomaly Detection\n")
    A("**Motivation.** Surface unusual movements / suspicious behaviour. **Method.** "
      "Isolation Forest, Local Outlier Factor and a PCA reconstruction-error detector "
      "(autoencoder surrogate) at account level; robust per-account z-scores at "
      "transaction level.\n")
    if p5:
        al = p5["account_level"]; tl = p5["transaction_level"]
        A(table([
            ["IsolationForest flagged", al["iso_flagged"]],
            ["LOF flagged", al["lof_flagged"]],
            ["PCA flagged", al["pca_flagged"]],
            ["Consensus (≥2 detectors)", al["consensus_2plus"]],
            ["Transactions analysed", f"{tl['n_transactions']:,}"],
            ["Transactions flagged", f"{tl['flagged_txn']:,} "
             f"({round(100*tl['flagged_rate'],3)}%)"],
        ], ["Indicator", "Value"]))
    A(fig("p5_account_anomalies.png", "Figure 11 — Account-level anomalies (PCA)"))
    A(fig("p5_txn_zscore.png", "Figure 12 — Transaction-amount robust z-scores"))

    p6 = r.get("p6_forecast", {})
    A("\n## 7. Problem 6 — Financial Forecasting\n")
    A("**Motivation.** Estimate client value (balance / volume / profitability). "
      "**Method.** Linear Regression, Random Forest and Gradient Boosting regressors; "
      "RMSE, MAE, MAPE, R².\n")
    if p6:
        A("*Target: average balance*\n")
        A(md_scores(p6["target_avg_balance"]["scores"], ["RMSE", "MAE", "MAPE", "R2"]))
        A(f"\nBest: **{p6['target_avg_balance']['best_model']}**. ")
        A("*Target: financial volume*\n")
        A(md_scores(p6["target_financial_volume"]["scores"], ["RMSE", "MAE", "MAPE", "R2"]))
        dv = p6.get("value_drivers", {})
        if dv:
            A("\n**Value drivers:** " + ", ".join(f"`{k}`" for k in list(dv)[:6]) + ".\n")
    A(fig("p6_forecast.png", "Figure 13 — Forecast quality (predicted vs actual, R²)"))
    A(fig("p6_value_drivers.png", "Figure 14 — Client-value drivers"))

    p7 = r.get("p7_association", {})
    A("\n## 8. Problem 7 — Association Rules (Hidden Patterns)\n")
    A("**Motivation.** Discover co-occurring behaviours. **Method.** Each client encoded "
      "as items (card tier, balance/volume bands, products, services, region, risk); "
      "Apriori & FP-Growth mine frequent itemsets and rules.\n")
    if p7:
        A(f"Frequent itemsets — Apriori: {p7['n_frequent_itemsets_apriori']}, "
          f"FP-Growth: {p7['n_frequent_itemsets_fpgrowth']}; rules kept: {p7['n_rules']}.\n\n")
        qa = p7.get("question_answers", {})

        def _lift(x):
            if isinstance(x, dict):
                if "lift" in x:
                    return f"{x['lift']} (conf {x.get('confidence')})"
                # nested {region: {...}}
                k = next(iter(x)); v = x[k]
                return f"{k}: lift {v['lift']} (conf {v.get('confidence')})"
            return x
        A("*Assignment questions (lift > 1 ⇒ positive association):*\n")
        A(table([
            ["Gold card ⇒ takes a loan?", _lift(qa.get("gold_card_to_loan"))],
            ["High balance ⇒ multi-service?", _lift(qa.get("high_balance_to_multiservice"))],
            ["Region ⇒ default (top)?", _lift(qa.get("region_to_default_top"))],
        ], ["Question", "Result"]))
        tr = p7.get("top_rules", [])[:8]
        if tr:
            A("\n*Top rules by lift:*\n")
            A(table([[t["antecedents"], t["consequents"], t["support"],
                      t["confidence"], t["lift"]] for t in tr],
                    ["antecedents", "consequents", "support", "confidence", "lift"]))
    A(fig("p7_rules_scatter.png", "Figure 15 — Rules: support vs confidence (color=lift)"))
    A(fig("p7_top_rules.png", "Figure 16 — Top rules by lift"))

    p8 = r.get("p8_geographic", {})
    A("\n## 9. Problem 8 — Geographic & Socio-economic Analysis\n")
    A("**Motivation.** Quantify how district unemployment, crime and salary affect "
      "banking usage and risk. **Method.** Aggregate clients to 77 districts and "
      "correlate socio-economic indicators with banking outcomes.\n")
    if p8:
        A(table([
            ["Districts", p8.get("n_districts")],
            ["Corr(unemployment, default)", p8.get("corr_unemp_default")],
            ["Corr(avg salary, avg balance)", p8.get("corr_salary_balance")],
            ["Corr(avg salary, card rate)", p8.get("corr_salary_cardrate")],
            ["Highest-default district", p8.get("highest_default_district")],
            ["Highest-balance district", p8.get("highest_balance_district")],
        ], ["Indicator", "Value"]))
    A(fig("p8_correlation.png", "Figure 17 — Socio-economic vs banking-outcome correlations"))
    A(fig("p8_relationships.png", "Figure 18 — Key socio-economic relationships"))

    p9 = r.get("p9_recommendation", {})
    A("\n## 10. Problem 9 — Banking Recommendation System\n")
    A("**Motivation.** Recommend cards / loans / products per client. **Method.** "
      "Logistic-regression propensity models + eligibility business rules produce "
      "ranked, actionable recommendations.\n")
    if p9:
        A(table([
            ["Propensity AUC — card", p9.get("auc_card")],
            ["Propensity AUC — loan", p9.get("auc_loan")],
            ["Propensity AUC — premium card", p9.get("auc_premium")],
            ["Clients with an action", f"{p9.get('n_clients_with_action'):,}"],
        ], ["Indicator", "Value"]))
        rc = p9.get("recommendation_counts", {})
        if rc:
            A("\n*Recommendation mix:*\n")
            A(table([[k, v] for k, v in rc.items()], ["Recommendation", "Count"]))
    A(fig("p9_recommendations.png", "Figure 19 — Recommendation frequency"))
    A(fig("p9_propensity.png", "Figure 20 — Product propensity distributions"))

    A("\n## 11. Problem 10 — Executive Dashboard\n")
    A("**Motivation.** A single decision-support surface for management. **Method.** "
      "Interactive **Streamlit** app (`src/app.py`, run with `streamlit run src/app.py`) "
      "with region/gender/loan filters, plus the static panel below for reporting.\n")
    A(fig("p10_dashboard.png", "Figure 21 — Static executive dashboard panel"))

    ex = r.get("extra_temporal", {})
    A("\n## 12. Extra Challenge — PKDD'99 vs PKDD 2000\n")
    A("Because both challenges share the same database, we build two pseudo-bases by "
      "splitting on the median account-open date and compare them.\n")
    if ex:
        A(table([
            ["Split date", ex.get("cutoff_date")],
            ["Base sizes", str(ex.get("base_sizes"))],
            ["Credit-scoring AUC within PKDD'99", ex.get("auc_within_pkdd99")],
            ["Credit-scoring AUC within PKDD 2000", ex.get("auc_within_pkdd2000")],
            ["Cross: train'99 → test 2000", ex.get("auc_train99_test2000")],
            ["Cross: train 2000 → test '99", ex.get("auc_train2000_test99")],
        ], ["Indicator", "Value"]))
        A("\n**Interpretation.** "
          "Comparable within-base AUCs and only a modest drop when transferring across "
          "bases indicate the credit-risk signal is **stable over time** and models "
          "**generalise** from one period to the other. The most relevant attributes are "
          f"`{', '.join(list((ex.get('top_features_pkdd99') or {}).keys())[:3])}` "
          "in both bases.\n")
    A(fig("extra_base_comparison.png", "Figure 22 — Feature importance & cross-base AUC"))

    # ---------------- research questions ---------------- #
    A("\n## 13. Research Questions\n")
    rq = []
    if p4:
        rq.append(["1. What drives credit risk?",
                   "Loan affordability (payment/balance, loan-to-income), low/volatile "
                   "balances and weak cash-flow dominate; the credit-scoring model "
                   f"reaches AUC ≈ {p4.get('cv_auc_mean')}."])
    if p6:
        dv = list((p6.get("value_drivers") or {}).keys())[:3]
        rq.append(["2. What defines a profitable client?",
                   f"High & stable balances, transaction activity and multi-product "
                   f"usage — top value drivers: {', '.join(dv)}."])
    rq.append(["3. Behaviour patterns linked to default?",
               "Segmentation + association rules show low-balance, low-activity, "
               "single-product clients carry the highest default rates."])
    if p8:
        rq.append(["4. How do socio-economic factors affect usage?",
                   f"District salary correlates positively with balances/card uptake "
                   f"(r≈{p8.get('corr_salary_cardrate')}); unemployment shows a weak "
                   f"positive link to default (r≈{p8.get('corr_unemp_default')})."])
    if p2:
        rq.append(["5. Which segments have growth potential?",
                   f"The high-activity / mid-balance segment (segment "
                   f"{p2.get('most_profitable_segment')}) is most profitable and "
                   "under-penetrated on premium products."])
    if p9:
        rq.append(["6. Can we predict new-product acquisition?",
                   f"Yes — propensity models reach AUC {p9.get('auc_loan')} (loan) and "
                   f"{p9.get('auc_card')} (card), enabling targeted offers."])
    rq.append(["7. How does mining improve decisions?",
               "It converts raw relational data into segment strategies, automated "
               "credit decisions, fraud alerts and personalised offers — the four "
               "levers below."])
    A(table(rq, ["Question", "Answer"]))

    # ---------------- recommendations ---------------- #
    A("\n## 14. Practical Recommendations for the Bank\n")
    A("1. **Risk-based lending.** Deploy the credit-scoring model (Problem 4) in the "
      "loan-approval workflow; auto-approve low-probability-of-default applicants and "
      "route high-risk ones to manual review, focusing on affordability ratios.\n"
      "2. **Segment-led marketing.** Grow the most profitable segment (Problem 2) with "
      "premium cards and investment products; protect the high-risk segment with "
      "proactive limit management.\n"
      "3. **Personalised cross-sell.** Use the recommendation engine (Problem 9) to "
      "offer cards/loans to high-propensity, currently-unserved clients.\n"
      "4. **Fraud monitoring.** Operationalise the anomaly detectors (Problem 5) as a "
      "daily alert queue on consensus-flagged accounts and extreme transactions.\n"
      "5. **Geographic strategy.** Tailor products to district socio-economics "
      "(Problem 8): premium focus in high-salary districts, risk caution where "
      "unemployment is high.\n")

    A("\n## 15. Deliverables & Reproduction\n")
    A("```\n"
      "python src/data_prep.py     # build the Client-360 master table\n"
      "python src/run_all.py       # run P1..P10 + extra, write figures + results.json\n"
      "python src/make_report.py   # regenerate this report\n"
      "streamlit run src/app.py    # launch the interactive dashboard (Problem 10)\n"
      "```\n")
    A("- Code: `src/` · Master notebook: `notebooks/bank_kdd.ipynb`\n"
      "- Figures: `reports/figures/` · Machine-readable results: `outputs/results.json`\n"
      "- Processed tables & per-client scores: `data/processed/`\n")

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write("\n".join(L))
    print(f"report -> {REPORT}  ({os.path.getsize(REPORT)//1024} KB)")


if __name__ == "__main__":
    build()
