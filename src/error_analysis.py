import pandas as pd


def create_misclassification_report(
    X_test: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Creates a dataframe of misclassified borrowers for error analysis.
    """

    report = X_test.copy()
    report["actual_default"] = predictions["actual_default"]
    report["predicted_default"] = predictions["predicted_default"]
    report["predicted_pd"] = predictions["predicted_pd"]

    report["error_type"] = "Correct"

    report.loc[
        (report["actual_default"] == 1) & (report["predicted_default"] == 0),
        "error_type",
    ] = "False Negative"

    report.loc[
        (report["actual_default"] == 0) & (report["predicted_default"] == 1),
        "error_type",
    ] = "False Positive"

    misclassified = report[report["error_type"] != "Correct"].copy()

    return misclassified.sort_values("predicted_pd", ascending=False)