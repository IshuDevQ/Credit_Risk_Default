import os

import pandas as pd

from src.config import (
    DATA_PATH,
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    CLASSIFICATION_THRESHOLD,
)
from src.data_loader import load_credit_data, inspect_dataset
from src.preprocessing import (
    split_features_target,
    identify_column_types,
    build_preprocessor,
    create_train_test_split,
    get_feature_names,
)
from src.models import build_all_models
from src.evaluation import evaluate_model, create_classification_report_dataframe
from src.feature_importance import extract_feature_importance
from src.error_analysis import create_misclassification_report
from src.plots import (
    plot_roc_curves,
    plot_confusion_matrix,
    plot_calibration_curve,
    plot_pd_distribution,
    plot_feature_importance,
)
from src.report_generator import generate_model_validation_report


def ensure_directories() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("reports/plots", exist_ok=True)


def main() -> None:
    ensure_directories()

    print("\n==============================")
    print("Credit Risk PD Model Validation")
    print("==============================")

    print("\nLoading dataset...")
    df = load_credit_data(DATA_PATH)

    inspect_dataset(df)

    print("\nPreparing features and target...")
    X, y = split_features_target(df, TARGET_COLUMN)

    numerical_columns, categorical_columns = identify_column_types(X)

    print("\nNumerical columns:")
    print(numerical_columns)

    print("\nCategorical columns:")
    print(categorical_columns)

    X_train, X_test, y_train, y_test = create_train_test_split(
        X=X,
        y=y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )

    models = build_all_models(preprocessor)

    fitted_models = {}
    metrics_list = []
    predictions_dict = {}
    confusion_matrices = {}
    probabilities = {}

    print("\nTraining and evaluating models...")

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        metrics, predictions, cm, y_probability = evaluate_model(
            model_name=model_name,
            model=model,
            X_test=X_test,
            y_test=y_test,
            threshold=CLASSIFICATION_THRESHOLD,
        )

        fitted_models[model_name] = model
        metrics_list.append(metrics)
        predictions_dict[model_name] = predictions
        confusion_matrices[model_name] = cm
        probabilities[model_name] = y_probability

        predictions.to_csv(
            f"reports/predictions_{model_name.lower().replace(' ', '_')}.csv",
            index=True,
        )

    metrics_df = pd.DataFrame(metrics_list)
    metrics_df = metrics_df.sort_values("auc_roc", ascending=False)

    print("\nModel Performance Summary")
    print("-------------------------")
    print(metrics_df.round(4).to_string(index=False))

    metrics_df.to_csv("reports/model_performance_summary.csv", index=False)

    best_model_name = metrics_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    best_predictions = predictions_dict[best_model_name]
    best_cm = confusion_matrices[best_model_name]
    best_probability = probabilities[best_model_name]

    print(f"\nBest model based on AUC-ROC: {best_model_name}")

    print("\nExtracting feature importance...")
    fitted_preprocessor = best_model.named_steps["preprocessor"]
    feature_names = get_feature_names(
        preprocessor=fitted_preprocessor,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )

    feature_importance = extract_feature_importance(
        fitted_model=best_model,
        feature_names=feature_names,
        model_name=best_model_name,
    )

    feature_importance.to_csv("reports/feature_importance_best_model.csv", index=False)

    print("\nCreating misclassification report...")
    misclassification_report = create_misclassification_report(
        X_test=X_test,
        predictions=best_predictions,
    )

    misclassification_report.to_csv(
        "reports/misclassification_report_best_model.csv",
        index=True,
    )

    print("\nGenerating classification report...")
    classification_report_df = create_classification_report_dataframe(
        y_true=y_test,
        y_pred=best_predictions["predicted_default"],
    )

    classification_report_df.to_csv(
        "reports/classification_report_best_model.csv",
        index=True,
    )

    print("\nGenerating plots...")
    plot_roc_curves(
        fitted_models=fitted_models,
        X_test=X_test,
        y_test=y_test,
        output_path="reports/plots/roc_curves.png",
    )

    plot_confusion_matrix(
        cm=best_cm,
        model_name=best_model_name,
        output_path="reports/plots/confusion_matrix_best_model.png",
    )

    plot_calibration_curve(
        model_name=best_model_name,
        y_test=y_test,
        y_probability=best_probability,
        output_path="reports/plots/calibration_curve_best_model.png",
    )

    plot_pd_distribution(
        predictions=best_predictions,
        model_name=best_model_name,
        output_path="reports/plots/pd_distribution_best_model.png",
    )

    plot_feature_importance(
        feature_importance=feature_importance,
        model_name=best_model_name,
        output_path="reports/plots/feature_importance_best_model.png",
    )

    print("\nGenerating model validation report...")
    generate_model_validation_report(
        metrics_df=metrics_df,
        best_model_name=best_model_name,
        output_path="reports/model_validation_report.md",
    )

    print("\nProject run complete.")
    print("Reports saved to reports/")
    print("Plots saved to reports/plots/")


if __name__ == "__main__":
    main()