import os
import glob
import pandas as pd


DATASET_FOLDER = "datasets"


def load_csv(path):

    for encoding in [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]:

        try:
            return pd.read_csv(
                path,
                encoding=encoding
            )

        except UnicodeDecodeError:
            continue

    raise ValueError(
        f"Could not read {path}"
    )


def main():

    files = glob.glob(
        os.path.join(
            DATASET_FOLDER,
            "*.csv"
        )
    )

    if not files:
        print(
            "No CSV files found in datasets/"
        )
        return

    print("=" * 70)
    print("DATASET DOCTOR - FINANCE DATASET INSPECTOR")
    print("=" * 70)

    for path in files:

        df = load_csv(path)

        print("\n" + "-" * 70)

        print(
            f"FILE: {os.path.basename(path)}"
        )

        print(
            f"Rows: {len(df)}"
        )

        print(
            f"Columns: {len(df.columns)}"
        )

        print(
            "Columns:"
        )

        for column in df.columns:

            print(
                f"  - {column} "
                f"({df[column].dtype})"
            )

        print(
            "\nMissing values:"
        )

        print(
            df.isna()
            .sum()
            .to_dict()
        )

        print(
            "\nFirst 3 rows:"
        )

        print(
            df.head(3).to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()