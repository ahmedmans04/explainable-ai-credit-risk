import os
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

# -----------------------------
# Page Config & Visible Disclaimer
# -----------------------------
st.set_page_config(page_title="Explainable Credit-Risk DSS", layout="wide")
st.title("Explainable & Responsible Credit-Risk Decision Support System")

st.warning(
    "**Human-Oversight Disclaimer:** This application is a decision-support tool only. "
    "Its predictions, probabilities, and explanations **support — and do not replace — human decision-making**. "
    "All credit decisions must be reviewed and approved by a qualified loan officer."
)

# -----------------------------
# Load Frozen Pipeline (No Retraining on Startup)
# -----------------------------
@st.cache_resource
def load_bundle(path="credit_risk_pipeline.joblib"):
    if not os.path.exists(path):
        st.error(f"Saved pipeline '{path}' not found. Run the notebook first to export it.")
        st.stop()
    bundle = joblib.load(path)
    rf_model = bundle["pipeline"].named_steps["model"]
    explainer = shap.TreeExplainer(rf_model)
    return bundle, explainer

bundle, rf_explainer = load_bundle()
pipeline = bundle["pipeline"]
threshold = bundle["threshold"]
model_version = bundle["model_version"]
feature_order = bundle["feature_order"]
num_cols = bundle["num_cols"]
cat_cols = bundle["cat_cols"]
num_bounds = bundle["num_bounds"]
cat_options = bundle["cat_options"]

SENSITIVE_COLS = ["age", "personal_status", "foreign_worker"]
MISSING_TOKEN = "<Missing / Unknown>"

# -----------------------------
# Feasible Counterfactual Helper (Immutable Locked, Realistic Improvements Only)
# -----------------------------
def find_feasible_counterfactual(row_df, pipe, thresh):
    orig_prob = float(pipe.predict_proba(row_df)[0, 1])
    orig_pred = int(orig_prob >= thresh)
    target_pred = 1 - orig_pred

    orig_dur = float(row_df["duration"].iloc[0]) if pd.notna(row_df["duration"].iloc[0]) else num_bounds["duration"]["median"]
    orig_amt = float(row_df["credit_amount"].iloc[0]) if pd.notna(row_df["credit_amount"].iloc[0]) else num_bounds["credit_amount"]["median"]
    orig_chk = str(row_df["checking_status"].iloc[0])
    orig_sav = str(row_df["savings_status"].iloc[0])

    candidates = []

    def try_candidate(changes_dict):
        mod = row_df.copy()
        for k, v in changes_dict.items():
            mod[k] = v
        new_prob = float(pipe.predict_proba(mod)[0, 1])
        if int(new_prob >= thresh) == target_pred:
            cost = len(changes_dict) * 1.0
            if "duration" in changes_dict:
                cost += abs(changes_dict["duration"] - orig_dur) / 60.0
            if "credit_amount" in changes_dict:
                cost += abs(changes_dict["credit_amount"] - orig_amt) / 10000.0
            candidates.append((cost, new_prob, changes_dict))

    if orig_pred == 1:
        # Realistic improvements only ("no checking" excluded as non-actionable dataset artifact)
        dur_opts = [d for d in [6, 12, 18, 24, 30, 36] if d < orig_dur]
        amt_opts = [round(orig_amt * f) for f in [0.85, 0.70, 0.55, 0.40] if orig_amt * f >= 250]
        chk_opts = [c for c in ["0<=X<200", ">=200"] if c != orig_chk]
        sav_opts = [s for s in ["100<=X<500", "500<=X<1000", ">=1000"] if s != orig_sav]
    else:
        dur_opts = [d for d in [24, 36, 48, 60] if d > orig_dur]
        amt_opts = [round(orig_amt * f) for f in [1.3, 1.6, 2.0, 2.5]]
        chk_opts = [c for c in ["<0", "0<=X<200"] if c != orig_chk]
        sav_opts = [s for s in ["<100"] if s != orig_sav]

    for d in dur_opts: try_candidate({"duration": d})
    for a in amt_opts: try_candidate({"credit_amount": a})
    for c in chk_opts: try_candidate({"checking_status": c})
    for s in sav_opts: try_candidate({"savings_status": s})

    if not candidates:
        for d in dur_opts:
            for a in amt_opts: try_candidate({"duration": d, "credit_amount": a})
            for c in chk_opts: try_candidate({"duration": d, "checking_status": c})
        for a in amt_opts:
            for c in chk_opts: try_candidate({"credit_amount": a, "checking_status": c})
        for c in chk_opts:
            for s in sav_opts: try_candidate({"checking_status": c, "savings_status": s})

    if not candidates:
        for d in dur_opts[:2]:
            for a in amt_opts[:2]:
                for c in chk_opts[:2]:
                    try_candidate({"duration": d, "credit_amount": a, "checking_status": c})

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    _, best_prob, best_changes = candidates[0]
    return {"orig_prob": orig_prob, "new_prob": best_prob, "changes": best_changes}

# -----------------------------
# Simple Audit Logger (Privacy-Safe: No Sensitive Data Logged)
# -----------------------------
def log_prediction(model_ver, pred_label, prob_bad):
    log_file = "audit_log.csv"
    entry = pd.DataFrame([{
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": model_ver,
        "predicted_category": pred_label,
        "prob_bad_risk": round(float(prob_bad), 4)
    }])
    header = not os.path.exists(log_file)
    entry.to_csv(log_file, mode="a", header=header, index=False)

# -----------------------------
# Sidebar: Input Controls + Explicit Range & Missing-Value Validation
# -----------------------------
st.sidebar.header("New Applicant Inputs")
st.sidebar.caption(f"Model: `{model_version}` | Threshold: `{threshold:.2f}`")
st.sidebar.caption("Leave a numeric box blank or pick `<Missing / Unknown>` to test missing-value handling.")

user_inputs = {}
validation_warnings = []
validation_errors = []

def render_input(col):
    if col in num_cols:
        b = num_bounds[col]
        val = st.sidebar.number_input(
            label=f"{col.replace('_', ' ').title()} (dev range: {b['min']:.0f}–{b['max']:.0f})",
            value=float(b["median"]),
            step=1.0,
            key=f"in_{col}"
        )
        if val is None:
            validation_warnings.append(f"'{col}' is missing — pipeline will impute using training median ({b['median']:.0f}).")
            return np.nan
        if val <= 0:
            validation_errors.append(f"'{col}' must be greater than 0 (received {val}).")
            return np.nan
        if val < b["min"] or val > b["max"]:
            validation_warnings.append(
                f"'{col}' ({val:.0f}) is outside training range [{b['min']:.0f}, {b['max']:.0f}]; prediction may be less reliable."
            )
        return float(val)
    else:
        opts = cat_options[col] + [MISSING_TOKEN]
        val = st.sidebar.selectbox(
            label=col.replace("_", " ").title(),
            options=opts,
            index=0,
            key=f"in_{col}"
        )
        if val == MISSING_TOKEN:
            validation_warnings.append(f"'{col}' is missing — pipeline will impute using most frequent category.")
            return np.nan
        return val

st.sidebar.subheader("Financial & Loan Details")
for col in [c for c in feature_order if c not in SENSITIVE_COLS]:
    user_inputs[col] = render_input(col)

with st.sidebar.expander("Protected / Sensitive Attributes (Required by Model, Never Logged)", expanded=False):
    st.caption("These attributes are required by the trained schema but are never displayed in decision summaries or stored in audit logs.")
    for col in [c for c in feature_order if c in SENSITIVE_COLS]:
        user_inputs[col] = render_input(col)

# -----------------------------
# Run Prediction & Explanations
# -----------------------------
if st.button("Evaluate Credit Risk", type="primary"):
    if validation_errors:
        for err in validation_errors:
            st.error(f"Invalid Input: {err}")
        st.stop()

    for w in validation_warnings:
        st.warning(f"Input Validation Notice: {w}")

    # Enforce exact training feature definitions & ordering
    input_df = pd.DataFrame([user_inputs])[feature_order]

    prob_bad = float(pipeline.predict_proba(input_df)[0, 1])
    pred_class = int(prob_bad >= threshold)
    pred_label = "High Risk (Bad Credit)" if pred_class == 1 else "Low Risk (Good Credit)"

    log_prediction(model_version, pred_label, prob_bad)

    # --- 1. Prediction & Uncertainty Warning ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Prediction Result")
        if pred_class == 1:
            st.error(f"**Category:** {pred_label}")
        else:
            st.success(f"**Category:** {pred_label}")
        st.metric("Predicted Probability of Bad Risk", f"{prob_bad:.1%}")
        st.caption(f"Decision threshold: {threshold:.0%} | Model version: `{model_version}`")

    with col2:
        st.subheader("Uncertainty & Confidence Warning")
        margin = abs(prob_bad - threshold)
        if margin < 0.10:
            st.warning(
                f"**High Uncertainty / Borderline Case:** Predicted risk ({prob_bad:.1%}) is within 10% "
                f"of the {threshold:.0%} decision threshold. **Mandatory human review** is recommended."
            )
        elif margin < 0.20:
            st.info(
                "**Moderate Confidence:** Verify supporting documents and review both supporting and opposing factors."
            )
        else:
            st.info(
                "**Higher Confidence Estimate:** Probability is still an approximation from historical data — "
                "confirm no unusual applicant circumstances apply."
            )

    # --- 2. Local SHAP Explanation (Supporting & Opposing Factors + Chart) ---
    st.divider()
    st.subheader("Local Explanation (Supporting & Opposing Factors)")

    pre = pipeline.named_steps["preprocessor"]
    X_in_proc = pre.transform(input_df)
    feat_names = pre.get_feature_names_out()
    shap_raw = rf_explainer.shap_values(X_in_proc)

    if isinstance(shap_raw, list):
        shap_vals = shap_raw[1][0]
    elif shap_raw.ndim == 3:
        shap_vals = shap_raw[0, :, 1]
    else:
        shap_vals = shap_raw[0]

    s = pd.Series(shap_vals, index=[f.replace("num__", "").replace("cat__", "") for f in feat_names])
    top8 = s.reindex(s.abs().sort_values(ascending=False).index).head(8)

    inc_factors = [(k, v) for k, v in top8.items() if v > 0]
    dec_factors = [(k, v) for k, v in top8.items() if v < 0]

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Factors Supporting Bad Risk (Increasing Risk):**")
        if inc_factors:
            for k, v in inc_factors[:4]:
                st.write(f"- `{k}` (`{v:+.3f}`)")
        else:
            st.write("- None in top drivers")

    with c_right:
        st.markdown("**Factors Opposing Bad Risk (Reducing Risk):**")
        if dec_factors:
            for k, v in dec_factors[:4]:
                st.write(f"- `{k}` (`{v:+.3f}`)")
        else:
            st.write("- None in top drivers")

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_vals = top8.iloc[::-1]
    colors = ["#d9534f" if v > 0 else "#4c9f70" for v in plot_vals.values]
    ax.barh(plot_vals.index, plot_vals.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP Impact on P(Bad Risk)")
    ax.set_title("Top 8 Local Feature Contributions (Approximation, Not Causality)")
    plt.tight_layout()
    st.pyplot(fig)

    # --- 3. Feasible Counterfactual Explanation ---
    st.divider()
    st.subheader("Feasible Counterfactual Explanation")
    cf = find_feasible_counterfactual(input_df, pipeline, threshold)
    if cf is None:
        st.info(
            "No small feasible adjustment to actionable loan terms or balances alone flipped the decision. "
            "(Immutable attributes such as age, personal status/sex, and foreign-worker status are strictly locked.)"
        )
    else:
        changes_list = [f"**{k}**: `{input_df[k].iloc[0]}` → `{v}`" for k, v in cf["changes"].items()]
        st.write(
            "Minimal realistic change: " + ", ".join(changes_list) +
            f" shifts predicted Bad Risk from **{cf['orig_prob']:.1%}** to **{cf['new_prob']:.1%}**, flipping the decision."
        )
        st.caption("Safeguard: Immutable attributes (age, personal status/sex, foreign worker) were kept unchanged.")

# -----------------------------
# Production Monitoring Plan & Privacy-Safe Audit Log
# -----------------------------
st.divider()
with st.expander("Production Monitoring Plan & Recent Audit Log"):
    st.markdown("""
    **How Production Data, Group Performance & Drift Would Be Monitored:**
    - **Input & Prediction Drift (Weekly):** Compute PSI and KS-test on key numerical features (`credit_amount`, `duration`) and predicted probabilities. `PSI ≥ 0.10` triggers a warning; `PSI ≥ 0.25` triggers human review and retraining.
    - **Group Fairness (Monthly):** Audit favorable-prediction rate, recall (Equal Opportunity), false-positive rate, and error rate across Age (`<30` vs. `>=30`) and Sex (`Female` vs. `Male`) subgroups.
    - **Model Performance & Calibration (Quarterly):** Once true repayment outcomes mature, re-evaluate ROC-AUC, Recall, Balanced Accuracy, and probability calibration.
    - **Privacy & Audit Safeguard:** Only UTC timestamp, model version, predicted category, and probability are recorded below — no sensitive personal data is stored.
    """)
    if os.path.exists("audit_log.csv"):
        st.dataframe(pd.read_csv("audit_log.csv").tail(10), use_container_width=True)
    else:
        st.caption("No predictions logged yet.")
