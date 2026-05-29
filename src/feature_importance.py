import numpy as np
import pandas as pd


def extract_feature_importance(
    fitted_model,
    feature_names: list[str],
    model_name: str,
) -> pd.DataFrame:
    """
    Extracts feature importance from Logistic Regression, Random Forest, or XGBoost.
    """

    classifier = fitted_model.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        importance_values = np.abs(classifier.coef_[0])
    elif hasattr(classifier, "feature_importances_"):
        importance_values = classifier.feature_importances_
    else:
        raise ValueError(f"Feature importance not available for {model_name}.")

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_values,
        }
    )

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["model"] = model_name

    return importance_df