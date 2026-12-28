# Model Card — Credit-Risk Decision Support Pipeline (`rf_credit_v1.0`)

## 1. Model Details
- **Model Type:** `scikit-learn` `Pipeline` combining `ColumnTransformer` (median/most-frequent imputation, `StandardScaler`, `OneHotEncoder`) with a tuned `RandomForestClassifier` (`n_estimators=400`, `min_samples_leaf=2`, `max_depth=None`, `class_weight="balanced"`, `random_state=42`).
- **Decision Threshold:** `0.35` on `P(Bad Risk)` (selected on 5-fold out-of-fold development predictions to balance default detection and false rejections).
- **Version:** `rf_credit_v1.0`

## 2. Intended Use & Users
- **Intended Users:** Bank loan officers and credit risk analysts.
- **Intended Use:** Decision-support triage to flag potentially high-risk loan applications for closer human review, accompanied by local SHAP explanations and feasible counterfactuals.
- **Out-of-Scope / Prohibited Use:** Fully automated loan rejection without human oversight, or deployment in a different country/economic era without retraining and legal compliance review.

## 3. Data & Split
- **Dataset:** UCI Statlog German Credit (`credit-g`, `1,000` applicants, `20` features, `70%` Good / `30%` Bad).
- **Split:** Stratified 80/20 split (`800` Development / `200` Untouched Test) created before any EDA, preprocessing, or tuning. Zero missing values, zero duplicates, zero index overlap.

## 4. Performance Summary
- **5-Fold Stratified CV (Dev, default 0.50):** RF ROC-AUC `0.796 ± 0.036` vs. Logistic Regression baseline ROC-AUC `0.784 ± 0.050`.
- **Untouched Test Set (`n = 200`, threshold = `0.35`):**
  - ROC-AUC: `0.803` | Balanced Accuracy: `0.729` | F1 (Bad): `0.615` | Recall (Bad): `0.800` | Precision (Bad): `0.500`
  - Confusion Matrix: `TN = 92`, `FP = 48`, `FN = 12`, `TP = 48`.

## 5. Fairness & Bias Assessment
- **Audited Groups:** Age (`<30` vs. `>=30`) and Sex (`Female` vs. `Male`, derived from `personal_status`).
- **Untouched Test Disparities (Uniform `0.35`):**
  - **Age:** Demographic Parity Difference (DPD) = `0.169`, Equal Opportunity Difference (EOD) = `0.149` (Younger approval `41.8%` vs. Older `58.7%`).
  - **Sex:** DPD = `0.135`, EOD = `0.205` (Female approval `42.6%` vs. Male `56.1%`; note small female test sample `n = 61`).
- **Mitigation Tested (Dev Set):** Adjusting the threshold for Younger (`<30`) to `0.41` reduced Age DPD (`0.167 → 0.060`) and Age EOD (`0.145 → 0.024`) while slightly improving F1 (`0.606 → 0.610`), at a modest Bad-Recall cost (`0.787 → 0.754`). A uniform threshold (`0.35`) was retained for deployment to avoid disparate treatment by age, with disparities flagged for human review.
- **Note:** Fairness metrics summarize statistical disparities on historical data; they do **not** guarantee legal or ethical fairness.

## 6. Limitations & Risks
- **Historical & Small Dataset:** Collected in 1990s Germany (`n = 1,000`); currency (Deutsche Marks) and economic norms do not directly transfer to modern lending.
- **Explanation Limitations:** SHAP and PDP approximate model associations, **not** real-world causality. Correlated features (e.g., `credit_amount` and `duration`) can distort PDPs, and dataset quirks (e.g., `"no checking"` having low historical default) require human sanity-checking of counterfactuals.
- **Drift Sensitivity:** Simulated inflation/downturn shifted predicted Bad-Risk flags from `48.0%` to `69.5%` (Prediction PSI = `0.240`).

## 7. Production Monitoring Plan
- **Weekly:** Track input & prediction PSI/KS-test (`PSI ≥ 0.10` warning; `PSI ≥ 0.25` triggers review/retraining).
- **Monthly:** Audit approval rates, recall, and error rates across age and sex subgroups.
- **Quarterly:** Re-evaluate ROC-AUC, Recall, and probability calibration once true repayment outcomes mature.
- **Auditability & Privacy:** Log only UTC timestamp, model version, predicted category, and probability in `audit_log.csv` (no sensitive personal attributes stored).
