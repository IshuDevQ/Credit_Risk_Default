from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def build_logistic_regression_model(preprocessor) -> Pipeline:
    """
    Builds Logistic Regression baseline model.
    """

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline


def build_random_forest_model(preprocessor) -> Pipeline:
    """
    Builds Random Forest model.
    """

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline


def build_xgboost_model(preprocessor) -> Pipeline:
    """
    Builds XGBoost model.
    """

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline


def build_all_models(preprocessor) -> dict:
    """
    Builds all models used in the project.
    """

    return {
        "Logistic Regression": build_logistic_regression_model(preprocessor),
        "Random Forest": build_random_forest_model(preprocessor),
        "XGBoost": build_xgboost_model(preprocessor),
    }