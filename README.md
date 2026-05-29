# Credit Risk Probability of Default Model Validation

This project builds and validates probability-of-default models using borrower-level credit risk data. It compares Logistic Regression, Random Forest, and XGBoost models to estimate the probability that a borrower will default.

The project focuses not only on prediction, but also on model validation, probability interpretation, feature importance, calibration, and misclassification analysis.

Dataset used: [Credit Risk Dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)

---

## Project Overview

The project performs a complete credit risk modelling workflow:

- Loads borrower-level credit risk data.
- Cleans missing values using preprocessing pipelines.
- Encodes categorical variables using one-hot encoding.
- Splits data into training and testing sets.
- Trains Logistic Regression, Random Forest, and XGBoost models.
- Predicts probability of default for each borrower.
- Evaluates models using AUC-ROC, KS statistic, accuracy, precision, recall, and F1-score.
- Generates ROC curves, confusion matrix, calibration curve, probability distribution, and feature importance plots.
- Produces misclassification analysis for false positives and false negatives.
- Generates an automated model validation report.

---

## Dataset

The dataset contains borrower-level credit attributes such as:

```text
person_age
person_income
person_home_ownership
person_emp_length
loan_intent
loan_grade
loan_amnt
loan_int_rate
loan_percent_income
cb_person_default_on_file
cb_person_cred_hist_length
loan_status
```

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

## Models Used

### Logistic Regression

Logistic Regression is used as an interpretable baseline model. It is widely used in credit scoring because it produces probability estimates and coefficients that can be interpreted as directional risk drivers.

### Random Forest

Random Forest is used as a nonlinear tree-based benchmark. It can capture interactions between borrower characteristics and is less sensitive to linearity assumptions.

### XGBoost

XGBoost is used as the strongest gradient-boosting model in this project. It is effective for structured tabular credit risk data and can capture nonlinear risk patterns.

---

## Model Validation Metrics

| Metric | Meaning |
|---|---|
| AUC-ROC | Measures ranking and separation ability |
| KS Statistic | Measures separation between defaults and non-defaults |
| Accuracy | Overall classification correctness |
| Precision | Share of predicted defaults that were actual defaults |
| Recall | Share of actual defaults correctly detected |
| F1-score | Balance between precision and recall |

AUC-ROC and KS statistic are especially important for probability-of-default modelling because they evaluate how well the model separates high-risk borrowers from low-risk borrowers.

---

## Model Performance Summary

The generated model validation report shows that XGBoost is the best-performing model based on AUC-ROC.

| Model | AUC-ROC | KS Statistic | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.9414 | 0.7281 | 0.9328 | 0.9686 | 0.7152 | 0.8228 |
| Random Forest | 0.9161 | 0.6964 | 0.8894 | 0.7389 | 0.7623 | 0.7504 |
| Logistic Regression | 0.8712 | 0.6100 | 0.8136 | 0.5515 | 0.7799 | 0.6461 |

---

## Visual Results

### ROC Curves

The ROC curve compares model performance across classification thresholds.

<p align="center">
  <img src="reports/plots/roc_curves.png" alt="ROC Curves" width="700">
</p>

---

### Confusion Matrix

The confusion matrix shows correct and incorrect predictions for the best-performing model.

<p align="center">
  <img src="reports/plots/confusion_matrix_best_model.png" alt="Confusion Matrix" width="650">
</p>

---

### Calibration Curve

The calibration curve compares predicted probability of default with observed default rates.

<p align="center">
  <img src="reports/plots/calibration_curve_best_model.png" alt="Calibration Curve" width="650">
</p>

---

### Probability of Default Distribution

This plot compares predicted probability distributions for actual defaulters and non-defaulters.

<p align="center">
  <img src="reports/plots/pd_distribution_best_model.png" alt="Probability of Default Distribution" width="700">
</p>

---

### Feature Importance

This plot shows the most important risk drivers for the best-performing model.

<p align="center">
  <img src="reports/plots/feature_importance_best_model.png" alt="Feature Importance" width="700">
</p>

---

## Misclassification Analysis

The project generates a misclassification report for the best-performing model.

It identifies:

```text
False Positives: non-default borrowers predicted as default
False Negatives: default borrowers predicted as non-default
```

False negatives are especially important in credit risk because they represent borrowers who actually defaulted but were predicted as low risk.

The report is saved at:

```text
reports/misclassification_report_best_model.csv
```

---

## Generated Outputs

Running the project generates:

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

## Model Validation Report

The project automatically generates a Markdown validation report at:

```text
reports/model_validation_report.md
```

The report summarizes:

- project objective
- dataset description
- models compared
- validation metrics
- model performance summary
- best model selection
- visual outputs
- misclassification analysis
- generated files
- assumptions
- limitations
- possible extensions

---

## Installation

Clone the repository and install dependencies:

```bash
git clone <your-repository-url>
cd Credit_Risk_Default
pip install -r requirements.txt
```

---

## How to Run

Place the Kaggle dataset CSV at:

```text
data/credit_risk_dataset.csv
```

Run the full project:

```bash
python main.py
```

Run tests:

```bash
pytest
```

---

## Project Structure

```text
Credit_Risk_Default/
|
├── data/
│   └── credit_risk_dataset.csv
|
├── reports/
│   ├── model_validation_report.md
│   ├── model_performance_summary.csv
│   ├── feature_importance_best_model.csv
│   ├── misclassification_report_best_model.csv
│   └── plots/
|
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── feature_importance.py
│   ├── error_analysis.py
│   ├── plots.py
│   └── report_generator.py
|
├── tests/
│   └── test_evaluation.py
|
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Model Assumptions

The current workflow assumes:

- the dataset is representative of the borrower population being studied
- the target variable correctly identifies default and non-default outcomes
- train and test data are drawn from the same distribution
- missing values can be handled through imputation
- categorical variables can be represented using one-hot encoding
- predicted probabilities are useful for ranking credit risk

---

## Limitations

- The dataset is a public Kaggle dataset and may not represent a production lending portfolio.
- Macroeconomic variables are not included.
- The model is trained on a static dataset and does not include time-based validation.
- The classification threshold is fixed at 0.50.
- XGBoost hyperparameters are not extensively tuned.
- Fairness, bias, and regulatory explainability checks are not included.
- Reject inference is not included.
- Population stability analysis is not included.

---

## Future Improvements

Possible extensions include:

- hyperparameter tuning using cross-validation
- SHAP explainability for XGBoost
- scorecard-style logistic regression
- threshold optimization based on business costs
- population stability index analysis
- reject inference
- time-based out-of-sample validation
- fairness and bias testing


