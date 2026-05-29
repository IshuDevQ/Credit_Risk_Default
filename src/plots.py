import os

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def ensure_plot_dir(output_dir: str = "reports/plots") -> None:
    os.makedirs(output_dir, exist_ok=True)


def plot_roc_curves(
    fitted_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: str,
) -> None:
    ensure_plot_dir()

    plt.figure(figsize=(8, 6))

    ax = plt.gca()

    for model_name, model in fitted_models.items():
        RocCurveDisplay.from_estimator(
            model,
            X_test,
            y_test,
            ax=ax,
            name=model_name,
        )

    plt.title("ROC Curves")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_confusion_matrix(
    cm,
    model_name: str,
    output_path: str,
) -> None:
    ensure_plot_dir()

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-Default", "Default"],
    )

    display.plot(values_format="d")
    plt.title(f"Confusion Matrix: {model_name}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_calibration_curve(
    model_name: str,
    y_test: pd.Series,
    y_probability,
    output_path: str,
) -> None:
    ensure_plot_dir()

    prob_true, prob_pred = calibration_curve(
        y_test,
        y_probability,
        n_bins=10,
        strategy="quantile",
    )

    plt.figure(figsize=(7, 5))
    plt.plot(prob_pred, prob_true, marker="o", label=model_name)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect Calibration")
    plt.title(f"Calibration Curve: {model_name}")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Default Rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_pd_distribution(
    predictions: pd.DataFrame,
    model_name: str,
    output_path: str,
) -> None:
    ensure_plot_dir()

    plt.figure(figsize=(8, 5))

    predictions[predictions["actual_default"] == 0]["predicted_pd"].hist(
        bins=40,
        alpha=0.6,
        label="Non-Default",
    )

    predictions[predictions["actual_default"] == 1]["predicted_pd"].hist(
        bins=40,
        alpha=0.6,
        label="Default",
    )

    plt.title(f"Predicted Probability of Default Distribution: {model_name}")
    plt.xlabel("Predicted Probability of Default")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_feature_importance(
    feature_importance: pd.DataFrame,
    model_name: str,
    output_path: str,
    top_n: int = 15,
) -> None:
    ensure_plot_dir()

    top_features = feature_importance.head(top_n).sort_values("importance")

    plt.figure(figsize=(9, 6))
    plt.barh(top_features["feature"], top_features["importance"])
    plt.title(f"Top {top_n} Feature Importance: {model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()