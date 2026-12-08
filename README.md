# Loan Approval Bias Audit — AIF360 + SHAP

An educational Responsible AI / machine-learning case study that audits a synthetic loan-approval classifier for group fairness, applies bias-mitigation techniques, and explains model predictions.

> **Disclaimer:** This project uses synthetic data only. It is not a real credit-scoring system, legal-compliance assessment, or evidence about any real lender or demographic group.

## Project highlights

- Synthetic dataset with an intentionally introduced historical approval gap and a correlated proxy feature
- Logistic Regression baseline that excludes the protected attribute from model inputs
- AIF360 fairness metrics: Statistical Parity Difference, Disparate Impact, Equal Opportunity Difference, and Average Odds Difference
- Pre-processing mitigation using Reweighing
- Equalized Odds post-processing fitted on validation data and evaluated on a held-out test set
- SHAP explanations and a matched-pair proxy-feature experiment
- Dynamic result tables and visualizations

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook Bias_Audit_Case_Study.ipynb
```

Run the notebook from top to bottom. AIF360's Equalized Odds post-processing may require a compatible optimization solver; see the [AIF360 installation documentation](https://aif360.readthedocs.io/en/latest/).

## Dataset and interpretation

The notebook generates 10,000 synthetic rows. Features include income, credit score, debt-to-income ratio, employment history, late payments, a binary industry-sector proxy, a simulated protected attribute, and a binary loan-approval label. No real applicant data is included.

Removing a protected attribute does not guarantee fairness because correlated proxy variables may remain. Demographic parity and equalized odds represent different fairness objectives. Mitigation can change both fairness metrics and predictive performance, so inspect the measured output rather than assuming improvement. The four-fifths rule is a screening heuristic in some contexts, not a universal legal test. SHAP explains model behavior; it does not establish causality or legal compliance.

## References

- [AI Fairness 360 documentation](https://aif360.readthedocs.io/)
- [SHAP documentation](https://shap.readthedocs.io/)
- Hardt, Price & Srebro (2016), *Equality of Opportunity in Supervised Learning*, NeurIPS.
- Kamiran & Calders (2012), *Data preprocessing techniques for classification without discrimination*, Knowledge and Information Systems.

## Author

Abhay Pratap
