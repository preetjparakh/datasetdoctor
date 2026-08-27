import os
import sys

import pandas as pd


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "datasets",
)


DATASETS = [
    ("original", "original.csv"),
    ("loan", "loan.csv"),
    ("german_credit", "german_credit_data.csv"),
    ("bank", "bank.csv"),
    ("personal_loan", "Bank_Personal_Loan_Modelling.csv"),
    ("personal_loan_copy", "Bank_Personal_Loan_Modelling(1).csv"),
    ("churn", "Churn_Modelling-selected-columns.csv"),
    ("credit_card_india", "CreditCardIndia.csv"),
    ("loan_prediction", "Loan Prediction.csv"),
]


def load_csv(path):

    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]

    last_error = None

    for encoding in encodings:

        try:

            df = pd.read_csv(
                path,
                encoding=encoding,
            )

            return df, encoding

        except UnicodeDecodeError as error:

            last_error = error

    raise ValueError(
        f"Could not read:\n{path}\n"
        f"Last error: {last_error}"
    )


def inspect_dataset(
    name,
    filename,
):

    path = os.path.join(
        DATASET_DIR,
        filename,
    )

    print()
    print("=" * 75)
    print(f"DATASET: {name}")
    print(f"FILE: {filename}")
    print("=" * 75)

    if not os.path.exists(path):

        print(
            "ERROR: File not found"
        )

        print(path)

        return None

    try:

        df, encoding = load_csv(
            path
        )

    except Exception as error:

        print(
            f"ERROR loading dataset: {error}"
        )

        return None

    print(
        f"Encoding: {encoding}"
    )

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print()
    print("Columns:")

    for column in df.columns:

        dtype = str(
            df[column].dtype
        )

        print(
            f"  - {column} ({dtype})"
        )

    print()
    print("Missing values:")

    missing = df.isna().sum()

    for column, count in missing.items():

        if count > 0:

            print(
                f"  {column}: {count}"
            )

    if missing.sum() == 0:

        print(
            "  None"
        )

    print()
    print("Unique values:")

    for column in df.columns:

        unique_count = (
            df[column]
            .nunique(
                dropna=True
            )
        )

        print(
            f"  {column}: "
            f"{unique_count}"
        )

    print()
    print("First 3 rows:")

    print(
        df.head(3).to_string(
            index=False
        )
    )

    return df


def main():

    print("=" * 75)
    print(
        "DATASET DOCTOR - FINANCE DATASET INSPECTOR"
    )
    print("=" * 75)

    loaded = {}

    for name, filename in DATASETS:

        df = inspect_dataset(
            name,
            filename,
        )

        if df is not None:

            loaded[name] = df

    print()
    print("=" * 75)
    print("DATASET SUMMARY")
    print("=" * 75)

    print()

    for name, df in loaded.items():

        print(
            f"{name:25s} "
            f"{len(df):8d} rows "
            f"{len(df.columns):4d} columns"
        )

    print()
    print(
        f"Successfully loaded: "
        f"{len(loaded)}/{len(DATASETS)}"
    )

    print()
    print(
        "Inspection complete."
    )


if __name__ == "__main__":
    main()