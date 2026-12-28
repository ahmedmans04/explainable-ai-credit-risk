# Explainable and Responsible Credit-Risk Decision Support System

An end-to-end, leakage-safe machine-learning pipeline and Streamlit web application for credit-risk decision support on the **UCI Statlog German Credit** dataset (`credit-g`, OpenML v1).

> **Disclaimer:** This system is an educational decision-support prototype. Predictions and explanations **support — and do not replace — human judgment** by a qualified credit officer.

## Project Structure
```text
.
├── credit_risk_xai_colab.ipynb   # Full reproducible analysis (seed = 42)
├── credit_risk_pipeline.joblib   # Frozen preprocessing + Random Forest pipeline
├── app.py                        # Streamlit decision-support web application
├── requirements.txt              # Python dependencies
├── MODEL_CARD.md                 # Responsible-AI model card
├── README.md                     # Setup and usage instructions
└── report.pdf                    # Technical report (6–10 pages)
```

## Key Results (Untouched 20% Test Set, `n = 200`, Threshold = `0.35`)
| Metric | Dev (5-Fold OOF) | Untouched Test Set |
| :--- | :---: | :---: |
| **ROC-AUC** | 0.795 | **0.803** |
| **Recall (Bad Risk)** | 0.787 | **0.800** |
| **Precision (Bad Risk)** | 0.492 | **0.500** |
| **F1-Score (Bad Risk)** | 0.606 | **0.615** |
| **Balanced Accuracy** | 0.720 | **0.729** |

## Installation & Execution

### 1. Clone and install dependencies
```bash
git clone <[YOUR_GITHUB_REPO_URL](https://github.com/ahmedmans04/explainable-ai-credit-risk)>
cd <YOUR_REPO_FOLDER>
pip install -r requirements.txt
```

### 2. Reproduce the analysis
Open `credit_risk_xai_colab.ipynb` in Google Colab or Jupyter Notebook and select **Run All**.  
This reproduces the stratified 80/20 split (`RANDOM_STATE = 42`), cross-validation, SHAP/PDP explanations, fairness audit, one-time test evaluation, drift experiment, and exports `credit_risk_pipeline.joblib`.

### 3. Run the Streamlit web application
```bash
streamlit run app.py
```
The app loads the saved `credit_risk_pipeline.joblib` directly without retraining, validates applicant inputs, displays local SHAP explanations and feasible counterfactuals (with immutable attributes locked), and logs non-sensitive prediction metadata to `audit_log.csv`.

## Data & Library Citations
- Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository / OpenML (`credit-g`, v1).
- Built with `scikit-learn`, `pandas`, `NumPy`, `SciPy`, `SHAP`, `Matplotlib`, `Seaborn`, and `Streamlit`.
