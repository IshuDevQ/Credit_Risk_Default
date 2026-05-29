import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def calculate_ks_statistic(
    y_true: pd.Series,
    y_probability: np.ndarray,
) -> float:
    """
    Calculates KS statistic for binary classification.

    KS = max difference between cumulative distributions of
    predicted probabilities for defaults and non-defaults.
    """

    data = pd.DataFrame(
        {
            "y_true": y_true,
            "y_probability": y_probability,
        }
    )

    defaults = data[data["y_true"] == 1]["y_probability"]
    non_defaults = data[data["y_true"] == 0]["y_probability"]

    thresholds = np.sort(data["y_probability"].unique())

    ks_values = []

    for threshold in thresholds:
        default_cdf = (defaults <= threshold).mean()
        non_default_cdf = (non_defaults <= threshold).mean()
        ks_values.append(abs(default_cdf - non_default_cdf))

    return max(ks_values)


def evaluate_model(
    model_name: str,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Evaluates a fitted model on test data.
    """

    y_probability = model.predict_proba(X_test)[:, 1]
    y_pred = (y_probability >= threshold).astype(int)

    auc = roc_auc_score(y_test, y_probability)
    ks = calculate_ks_statistic(y_test, y_probability)

    metrics = {
        "model": model_name,
        "auc_roc": auc,
        "ks_statistic": ks,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }

    predictions = pd.DataFrame(
        {
            "actual_default": y_test.values,
            "predicted_default": y_pred,
            "predicted_pd": y_probability,
        },
        index=y_test.index,
    )

    cm = confusion_matrix(y_test, y_pred)

    return metrics, predictions, cm, y_probability


def create_classification_report_dataframe(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """
    Converts sklearn classification report to dataframe.
    """

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    return pd.DataFrame(report).transpose()