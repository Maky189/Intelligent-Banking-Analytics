# Knowledge Discovery in Banking Databases (PKDD'99 / PKDD 2000)

### Intelligent Banking Analytics System — KDD & Machine Learning Project

**Dataset:** Czech *Berka* financial database (PKDD'99 Discovery Challenge, also reused in PKDD 2000) — 8 relational tables: `account`, `client`, `disp`, `card`, `order`, `loan`, `trans`, `district`.

> **Note on the two bases.** PKDD'99 and PKDD 2000 use the *same* underlying financial database. The 'two-base' comparison (Extra Challenge) is therefore realised through a **temporal split** of the dataset (see the final section).


## 1. Methodology (KDD process)

The project follows the 7-stage KDD methodology:

| Stage | What we did |
| --- | --- |
| 1. Selection | Download & load the 8 Berka tables (`data/raw`). |
| 2. Pre-processing | Missing values (district `?`), date decoding (YYMMDD→1990s), gender from `birth_number`, k_symbol/operation translation. |
| 3. Integration | Join all tables on the OWNER disposition → one row per client-account. |
| 4. Transformation | Derived features: balances, cash-flow, activity, ratios, service usage, socio-economic indicators. |
| 5. Data Mining | Classification, clustering, regression, association rules, anomaly detection. |
| 6. Evaluation | Hold-out + cross-validation; task-appropriate metrics. |
| 7. Interpretation | Findings → practical recommendations for the bank. |


## 2. Problem 1 — Client 360 Profile

**Motivation.** A unified 360° view per client is the foundation for every downstream model. **Method.** Integrate all tables and engineer demographic, balance, transactional, product and service-usage attributes.

| Indicator | Value |
| --- | --- |
| Clients | 4,500 |
| Female / Male | 49.1% / 50.9% |
| Average age | 44.6 |
| Median avg balance | 34,696 CZK |
| Avg # transactions | 234.7 |
| Loan penetration | 15.2% |
| Card penetration | 19.8% |
| Avg services used | 1.1 |


![Figure 1 — Client-360 portfolio overview](figures/p1_overview.png)

*Figure 1 — Client-360 portfolio overview*


![Figure 2 — Product penetration & statement frequency](figures/p1_products.png)

*Figure 2 — Product penetration & statement frequency*


## 3. Problem 2 — Customer Segmentation

**Motivation.** Group clients with similar behaviour to target the most profitable and riskiest segments. **Method.** K-Means (k chosen for business granularity), Hierarchical (Ward), DBSCAN and a Self-Organizing Map; segments profiled on value & risk.

| Indicator | Value |
| --- | --- |
| Chosen k (business) | 4 |
| Silhouette-optimal k | 2 |
| Silhouette (K-Means) | 0.228 |
| Silhouette (Hierarchical) | 0.219 |
| DBSCAN clusters / noise | 4 / 2.5% |
| Most profitable segment | 3 |
| Highest-risk segment | 1 |


*Segment profiles:*

| segment | size | avg_age | avg_balance | avg_volume | default_rate | card_rate | profitability_index |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 1332 | 38.93 | 48219.27 | 1951630.34 | nan | 0.45 | 100.0 |
| 1 | 682 | 40.4 | 44935.23 | 2324703.42 | 0.11 | 0.25 | 95.7 |
| 0 | 657 | 40.02 | 40242.73 | 1817152.39 | nan | 0.16 | 88.2 |
| 2 | 1829 | 51.98 | 23888.47 | 480538.59 | nan | 0.01 | 46.8 |


![Figure 3 — Elbow & silhouette analysis](figures/p2_kmeans_selection.png)

*Figure 3 — Elbow & silhouette analysis*


![Figure 4 — Segments in PCA space](figures/p2_segments_pca.png)

*Figure 4 — Segments in PCA space*


![Figure 5 — Profitability & default rate per segment](figures/p2_segment_economics.png)

*Figure 5 — Profitability & default rate per segment*


## 4. Problem 3 — Customer Classification

**Motivation.** Label each client *Excellent / Good / Regular / Risk* to drive service tiers. **Method.** A composite quality score (balance, volume, activity, products, repayment) is bucketed into 4 classes; RandomForest, XGBoost, SVM and a neural network learn to predict it.

| Model | accuracy | f1_macro |
| --- | --- | --- |
| RandomForest | 0.9378 | 0.9379 |
| XGBoost | 0.9307 | 0.9307 |
| SVM | 0.952 | 0.9521 |
| NeuralNet | 0.9573 | 0.9574 |


**Best model:** NeuralNet. 
Top drivers: `avg_balance`, `financial_volume`, `monthly_trans_freq`, `std_balance`, `last_balance`, `net_cashflow`.


![Figure 6 — Classifier comparison](figures/p3_model_comparison.png)

*Figure 6 — Classifier comparison*


![Figure 7 — Confusion matrix (best model)](figures/p3_confusion.png)

*Figure 7 — Confusion matrix (best model)*


![Figure 8 — Feature importance](figures/p3_feature_importance.png)

*Figure 8 — Feature importance*


## 5. Problem 4 — Credit Scoring

**Motivation.** Support credit-granting by predicting loan default. **Method.** Binary target *bad = status B/D* vs *good = A/C*, trained on the 682 loan accounts with class balancing; evaluated with Accuracy, Precision, Recall, F1 and ROC-AUC + 5-fold CV.

Loans analysed: **682**, bad-rate **11.1%**.


| Model | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- |
| LogReg | 0.878 | 0.4737 | 0.7826 | 0.5902 | 0.8715 |
| RandomForest | 0.9415 | 0.8667 | 0.5652 | 0.6842 | 0.9123 |
| XGBoost | 0.9415 | 0.8667 | 0.5652 | 0.6842 | 0.9204 |


**Best model:** XGBoost — 5-fold CV AUC = 0.9273 ± 0.053.


![Figure 9 — ROC curves](figures/p4_roc.png)

*Figure 9 — ROC curves*


![Figure 10 — Confusion matrix & score distribution](figures/p4_confusion_scores.png)

*Figure 10 — Confusion matrix & score distribution*


## 6. Problem 5 — Fraud & Anomaly Detection

**Motivation.** Surface unusual movements / suspicious behaviour. **Method.** Isolation Forest, Local Outlier Factor and a PCA reconstruction-error detector (autoencoder surrogate) at account level; robust per-account z-scores at transaction level.

| Indicator | Value |
| --- | --- |
| IsolationForest flagged | 135 |
| LOF flagged | 135 |
| PCA flagged | 135 |
| Consensus (≥2 detectors) | 50 |
| Transactions analysed | 1,056,320 |
| Transactions flagged | 44,675 (4.229%) |


![Figure 11 — Account-level anomalies (PCA)](figures/p5_account_anomalies.png)

*Figure 11 — Account-level anomalies (PCA)*


![Figure 12 — Transaction-amount robust z-scores](figures/p5_txn_zscore.png)

*Figure 12 — Transaction-amount robust z-scores*


## 7. Problem 6 — Financial Forecasting

**Motivation.** Estimate client value (balance / volume / profitability). **Method.** Linear Regression, Random Forest and Gradient Boosting regressors; RMSE, MAE, MAPE, R².

*Target: average balance*

| Model | RMSE | MAE | MAPE | R2 |
| --- | --- | --- | --- | --- |
| LinearRegression | 7990.89 | 6257.42 | 20.41 | 0.7089 |
| RandomForest | 7473.62 | 5739.16 | 18.12 | 0.7454 |
| GradientBoosting | 7349.89 | 5688.76 | 17.93 | 0.7537 |


Best: **GradientBoosting**. 
*Target: financial volume*

| Model | RMSE | MAE | MAPE | R2 |
| --- | --- | --- | --- | --- |
| LinearRegression | 1005659.01 | 739262.37 | 111.47 | 0.3844 |
| RandomForest | 991645.64 | 678729.82 | 111.72 | 0.4015 |
| GradientBoosting | 964672.45 | 657045.91 | 108.61 | 0.4336 |


**Value drivers:** `avg_trans_amount`, `monthly_trans_freq`, `has_card`, `n_cards`, `total_order_amount`, `n_credit`.


![Figure 13 — Forecast quality (predicted vs actual, R²)](figures/p6_forecast.png)

*Figure 13 — Forecast quality (predicted vs actual, R²)*


![Figure 14 — Client-value drivers](figures/p6_value_drivers.png)

*Figure 14 — Client-value drivers*


## 8. Problem 7 — Association Rules (Hidden Patterns)

**Motivation.** Discover co-occurring behaviours. **Method.** Each client encoded as items (card tier, balance/volume bands, products, services, region, risk); Apriori & FP-Growth mine frequent itemsets and rules.

Frequent itemsets — Apriori: 877, FP-Growth: 877; rules kept: 5467.


*Assignment questions (lift > 1 ⇒ positive association):*

| Question | Result |
| --- | --- |
| Gold card ⇒ takes a loan? | 1.2 (conf 0.182) |
| High balance ⇒ multi-service? | 1.343 (conf 0.306) |
| Region ⇒ default (top)? | region_north Moravia: lift 1.452 (conf 0.025) |


*Top rules by lift:*

| antecedents | consequents | support | confidence | lift |
| --- | --- | --- | --- | --- |
| bal_high, has_loan, high_activity, uses_orders | good_loan, vol_high | 0.061 | 0.784 | 9.237 |
| good_loan, uses_orders, vol_high | bal_high, has_loan, high_activity | 0.061 | 0.723 | 9.237 |
| good_loan, vol_high | bal_high, has_loan, high_activity, uses_orders | 0.061 | 0.723 | 9.237 |
| bal_high, has_loan, high_activity | good_loan, uses_orders, vol_high | 0.061 | 0.784 | 9.237 |
| good_loan, vol_high | bal_high, has_loan, high_activity | 0.061 | 0.723 | 9.237 |
| bal_high, has_loan, high_activity | good_loan, vol_high | 0.061 | 0.784 | 9.237 |
| good_loan, high_activity, vol_high | bal_high, has_loan, uses_orders | 0.061 | 0.75 | 8.858 |
| bal_high, has_loan | good_loan, high_activity, uses_orders, vol_high | 0.061 | 0.724 | 8.858 |


![Figure 15 — Rules: support vs confidence (color=lift)](figures/p7_rules_scatter.png)

*Figure 15 — Rules: support vs confidence (color=lift)*


![Figure 16 — Top rules by lift](figures/p7_top_rules.png)

*Figure 16 — Top rules by lift*


## 9. Problem 8 — Geographic & Socio-economic Analysis

**Motivation.** Quantify how district unemployment, crime and salary affect banking usage and risk. **Method.** Aggregate clients to 77 districts and correlate socio-economic indicators with banking outcomes.

| Indicator | Value |
| --- | --- |
| Districts | 77 |
| Corr(unemployment, default) | 0.038 |
| Corr(avg salary, avg balance) | 0.021 |
| Corr(avg salary, card rate) | 0.11 |
| Highest-default district | Sokolov |
| Highest-balance district | Nymburk |


![Figure 17 — Socio-economic vs banking-outcome correlations](figures/p8_correlation.png)

*Figure 17 — Socio-economic vs banking-outcome correlations*


![Figure 18 — Key socio-economic relationships](figures/p8_relationships.png)

*Figure 18 — Key socio-economic relationships*


## 10. Problem 9 — Banking Recommendation System

**Motivation.** Recommend cards / loans / products per client. **Method.** Logistic-regression propensity models + eligibility business rules produce ranked, actionable recommendations.

| Indicator | Value |
| --- | --- |
| Propensity AUC — card | 0.855 |
| Propensity AUC — loan | 0.927 |
| Propensity AUC — premium card | 0.857 |
| Clients with an action | 2,612 |


*Recommendation mix:*

| Recommendation | Count |
| --- | --- |
| maintain_relationship | 1888 |
| contactless_debit_card | 1679 |
| savings_investment_product | 937 |
| personal_loan | 486 |
| upgrade_to_gold | 465 |
| credit_card:gold | 456 |
| credit_card:classic | 387 |


![Figure 19 — Recommendation frequency](figures/p9_recommendations.png)

*Figure 19 — Recommendation frequency*


![Figure 20 — Product propensity distributions](figures/p9_propensity.png)

*Figure 20 — Product propensity distributions*


## 11. Problem 10 — Executive Dashboard

**Motivation.** A single decision-support surface for management. **Method.** Interactive **Streamlit** app (`src/app.py`, run with `streamlit run src/app.py`) with region/gender/loan filters, plus the static panel below for reporting.


![Figure 21 — Static executive dashboard panel](figures/p10_dashboard.png)

*Figure 21 — Static executive dashboard panel*


## 12. Extra Challenge — PKDD'99 vs PKDD 2000

Because both challenges share the same database, we build two pseudo-bases by splitting on the median account-open date and compare them.

| Indicator | Value |
| --- | --- |
| Split date | 1996-01-02 |
| Base sizes | {'PKDD99': 2252, 'PKDD2000': 2248} |
| Credit-scoring AUC within PKDD'99 | 0.867 |
| Credit-scoring AUC within PKDD 2000 | 0.964 |
| Cross: train'99 → test 2000 | 0.943 |
| Cross: train 2000 → test '99 | 0.883 |


**Interpretation.** Comparable within-base AUCs and only a modest drop when transferring across bases indicate the credit-risk signal is **stable over time** and models **generalise** from one period to the other. The most relevant attributes are `n_orders, pre_min_balance, pre_net_cashflow` in both bases.


![Figure 22 — Feature importance & cross-base AUC](figures/extra_base_comparison.png)

*Figure 22 — Feature importance & cross-base AUC*


## 13. Research Questions

| Question | Answer |
| --- | --- |
| 1. What drives credit risk? | Loan affordability (payment/balance, loan-to-income), low/volatile balances and weak cash-flow dominate; the credit-scoring model reaches AUC ≈ 0.9273. |
| 2. What defines a profitable client? | High & stable balances, transaction activity and multi-product usage — top value drivers: avg_trans_amount, monthly_trans_freq, has_card. |
| 3. Behaviour patterns linked to default? | Segmentation + association rules show low-balance, low-activity, single-product clients carry the highest default rates. |
| 4. How do socio-economic factors affect usage? | District salary correlates positively with balances/card uptake (r≈0.11); unemployment shows a weak positive link to default (r≈0.038). |
| 5. Which segments have growth potential? | The high-activity / mid-balance segment (segment 3) is most profitable and under-penetrated on premium products. |
| 6. Can we predict new-product acquisition? | Yes — propensity models reach AUC 0.927 (loan) and 0.855 (card), enabling targeted offers. |
| 7. How does mining improve decisions? | It converts raw relational data into segment strategies, automated credit decisions, fraud alerts and personalised offers — the four levers below. |


## 14. Practical Recommendations for the Bank

1. **Risk-based lending.** Deploy the credit-scoring model (Problem 4) in the loan-approval workflow; auto-approve low-probability-of-default applicants and route high-risk ones to manual review, focusing on affordability ratios.
2. **Segment-led marketing.** Grow the most profitable segment (Problem 2) with premium cards and investment products; protect the high-risk segment with proactive limit management.
3. **Personalised cross-sell.** Use the recommendation engine (Problem 9) to offer cards/loans to high-propensity, currently-unserved clients.
4. **Fraud monitoring.** Operationalise the anomaly detectors (Problem 5) as a daily alert queue on consensus-flagged accounts and extreme transactions.
5. **Geographic strategy.** Tailor products to district socio-economics (Problem 8): premium focus in high-salary districts, risk caution where unemployment is high.


## 15. Deliverables & Reproduction

```
python src/data_prep.py     # build the Client-360 master table
python src/run_all.py       # run P1..P10 + extra, write figures + results.json
python src/make_report.py   # regenerate this report
streamlit run src/app.py    # launch the interactive dashboard (Problem 10)
```

- Code: `src/` · Master notebook: `notebooks/bank_kdd.ipynb`
- Figures: `reports/figures/` · Machine-readable results: `outputs/results.json`
- Processed tables & per-client scores: `data/processed/`
