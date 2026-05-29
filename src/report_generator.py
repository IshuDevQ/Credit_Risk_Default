import os
from datetime import datetime

import pandas as pd


def generate_model_validation_report(
    metrics_df: pd.DataFrame,
    best_model_name: str,
    output_path: str = "reports/model_validation_report.md",
) -> None:
    """
    Generate a Markdown model validation report for the credit risk
    probability-of-default modelling project.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    metrics_table = metrics_df.round(4).to_markdown(index=False)

    report = f"""# Credit Risk Probability of Default Model Validation Report

Generated on: `{report_date}`

---

## 1. Model Objective

The objective of this project is to build and validate probability-of-default models using borrower-level credit risk data.

The models estimate the probability that a borrower will default. This probability is useful for credit risk assessment, loan approval support, pricing decisions, portfolio monitoring, and model validation analysis.

---

## 2. Dataset

This project uses the public Kaggle Credit Risk Dataset.

Dataset link:

```text
https://www.kaggle.com/datasets/laotse/credit-risk-dataset
```

The dataset contains borrower-level credit attributes such as income, employment length, home ownership, loan intent, loan grade, loan amount, interest rate, loan percent income, historical default flag, credit history length, and loan status.

The target variable is:

```text
loan_status
```

where:

```text
0 = non-default
1 = default
```

---

## 3. Models Compared

The project compares three classification models:

```text
Logistic Regression
Random Forest
XGBoost
```

Logistic Regression is used as an interpretable baseline model. Random Forest and XGBoost are used as nonlinear machine learning models that can capture interactions between borrower characteristics.

---

## 4. Model Validation Metrics

The models are evaluated using the following validation metrics:

| Metric | Purpose |
|---|---|
| AUC-ROC | Measures ranking and separation ability |
| KS Statistic | Measures separation between defaults and non-defaults |
| Accuracy | Measures overall classification correctness |
| Precision | Measures how many predicted defaults were actual defaults |
| Recall | Measures how many actual defaults were detected |
| F1-score | Balances precision and recall |

AUC-ROC and KS statistic are especially important for probability-of-default modelling because they evaluate how well the model separates risky borrowers from safer borrowers.

---

## 5. Model Performance Summary

{metrics_table}

The best model based on AUC-ROC is:

```text
{best_model_name}
```

---

## 6. Visual Outputs

The project generates the following validation plots.

### ROC Curves

The ROC curve compares the true positive rate and false positive rate across classification thresholds.

![ROC Curves](plots/roc_curves.png)

---

### Confusion Matrix

The confusion matrix shows correct and incorrect predictions for the best model at the selected classification threshold.

![Confusion Matrix](plots/confusion_matrix_best_model.png)

---

### Calibration Curve

The calibration curve compares predicted probability of default with observed default frequency.

![Calibration Curve](plots/calibration_curve_best_model.png)

---

### Probability of Default Distribution

This plot compares predicted probability of default distributions for actual defaulters and non-defaulters.

![PD Distribution](plots/pd_distribution_best_model.png)

---

### Feature Importance

This plot shows the most important risk drivers for the best-performing model.

![Feature Importance](plots/feature_importance_best_model.png)

---

## 7. Model Validation Interpretation

A strong credit risk model should rank risky borrowers above safer borrowers, separate defaulters from non-defaulters, and produce probability estimates that are meaningful for decision-making.

AUC-ROC evaluates discrimination power. KS statistic measures the maximum separation between the score distributions of defaulters and non-defaulters. Precision, recall, and F1-score evaluate classification performance at a fixed threshold. Calibration curves evaluate whether predicted probabilities align with observed default rates.

---

## 8. Misclassification Analysis

The project generates a misclassification report for the best-performing model. This report identifies:

```text
False Positives: non-default borrowers predicted as default
False Negatives: default borrowers predicted as non-default
```

False negatives are particularly important in credit risk because they represent borrowers who actually defaulted but were predicted as low risk.

The misclassification report is saved as:

```text
reports/misclassification_report_best_model.csv
```

---

## 9. Generated Files

The project generates the following outputs:

```text
reports/model_performance_summary.csv
reports/predictions_logistic_regression.csv
reports/predictions_random_forest.csv
reports/predictions_xgboost.csv
reports/feature_importance_best_model.csv
reports/misclassification_report_best_model.csv
reports/classification_report_best_model.csv
reports/model_validation_report.md
reports/plots/roc_curves.png
reports/plots/confusion_matrix_best_model.png
reports/plots/calibration_curve_best_model.png
reports/plots/pd_distribution_best_model.png
reports/plots/feature_importance_best_model.png
```

---

## 10. Model Assumptions

The current modelling workflow assumes:

- the dataset is representative of the borrower population being studied,
- the target variable correctly identifies default and non-default outcomes,
- train and test data are drawn from the same distribution,
- missing values can be handled through imputation,
- categorical variables can be represented through one-hot encoding,
- predicted probabilities are useful for ranking credit risk.

---

## 11. Limitations

The current project has the following limitations:

- The dataset is a public Kaggle dataset and may not represent a production lending portfolio.
- Macroeconomic variables are not included.
- The model is trained on a static dataset and does not include time-based validation.
- The classification threshold is fixed at 0.50.
- XGBoost hyperparameters are not extensively tuned.
- Fairness, bias, and regulatory explainability checks are not included.
- Reject inference is not included.
- Population stability analysis is not included.

---

## 12. Possible Extensions

Future improvements could include:

- hyperparameter tuning using cross-validation,
- SHAP explainability for XGBoost,
- scorecard-style logistic regression,
- threshold optimization based on business costs,
- population stability index analysis,
- reject inference,
- time-based out-of-sample validation,
- fairness and bias testing,
- Streamlit dashboard visualization.

---

## 13. Conclusion

This project implements and validates a probability-of-default modelling workflow using Logistic Regression, Random Forest, and XGBoost. It evaluates model performance using AUC-ROC, KS statistic, precision, recall, F1-score, confusion matrix, calibration curve, feature importance, and misclassification analysis.

The framework demonstrates practical skills in credit risk modelling, probability prediction, machine learning model validation, feature interpretation, and Python-based risk analytics.
"""

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(report)