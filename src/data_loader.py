import pandas as pd


def load_credit_data(file_path: str) -> pd.DataFrame:
    """
    Loads the credit risk dataset from CSV.
    """

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    df.columns = df.columns.str.strip()

    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """
    Prints basic dataset information.
    """

    print("\n==============================")
    print("Dataset Inspection")
    print("==============================")

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nTarget Distribution:")
    print(df["loan_status"].value_counts(normalize=True).round(4))