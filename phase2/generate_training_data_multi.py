import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(
    0,
    PROJECT_ROOT
)


from phase2.feature_extractor import (
    FEATURE_NAMES,
    extract_finance_features,
)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASETS = [
    {
        "name": "original",
        "path": r"C:\Users\I Am Winner\Desktop\preet\projects\datasetdoctorphase1.1\datasets\original.csv",
        "target": "default",
        "task": "Classification",
    },

    {
        "name": "loan",
        "path": r"C:\Users\I Am Winner\Desktop\preet\projects\datasetdoctorphase1.1\datasets\loan.csv",
        "target": "Loan_Status",
        "task": "Classification",
    },

    {
        "name": "german_credit",
        "path": r"C:\Users\I Am Winner\Desktop\preet\projects\datasetdoctorphase1.1\datasets\german_credit_data.csv",
        "target": "Risk",
        "task": "Classification",
    },

    {
        "name": "bank",
        "path": r"C:\Users\I Am Winner\Desktop\preet\projects\datasetdoctorphase1.1\datasets\bank.csv",
        "target": "deposit",
        "task": "Classification",
    },

    {
        "name": "personal_loan",
        "path": r"C:\Users\I Am Winner\Desktop\preet\projects\datasetdoctorphase1.1\datasets\Bank_Personal_Loan_Modelling.csv",
        "target": "Personal Loan",
        "task": "Classification",
    },

]

# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path(
    "phase2_training_data"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "finance_training_dataset_multi.csv"
)


# ============================================================
# TRAINING SETTINGS
# ============================================================

RANDOM_SEED = 42

VARIANTS_PER_SCENARIO = 10


# ============================================================
# DATA LOADING
# ============================================================

def load_csv(path):

    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]

    for encoding in encodings:

        try:

            df = pd.read_csv(
                path,
                encoding=encoding
            )

            print(
                f"Loaded using {encoding}: "
                f"{os.path.basename(path)}"
            )

            return df

        except UnicodeDecodeError:

            continue

    raise ValueError(
        f"Could not read {path}"
    )


# ============================================================
# BASIC HELPERS
# ============================================================

def safe_ratio(a, b):

    if b == 0:
        return 0.0

    return float(a / b)


# ============================================================
# DATASET QUALITY SCORE
# ============================================================

def calculate_quality_score(
    df,
    target,
):

    if df.empty:
        return 0.0

    rows = len(df)
    columns = len(df.columns)

    total_cells = rows * columns

    if total_cells == 0:
        return 0.0

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_rate = (
        df.isna().sum().sum()
        / total_cells
    )

    missing_penalty = min(
        30.0,
        missing_rate * 120.0
    )

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    duplicate_rate = (
        df.duplicated().mean()
    )

    duplicate_penalty = min(
        15.0,
        duplicate_rate * 100.0
    )

    # --------------------------------------------------------
    # Numeric outliers
    # --------------------------------------------------------

    numeric_columns = (
        df.select_dtypes(
            include=np.number
        )
        .columns
        .tolist()
    )

    outlier_rates = []

    for column in numeric_columns:

        if column == target:
            continue

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if len(series) < 5:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr <= 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        rate = (
            (
                (series < lower)
                |
                (series > upper)
            )
            .mean()
        )

        outlier_rates.append(rate)

    mean_outlier_rate = (
        float(np.mean(outlier_rates))
        if outlier_rates
        else 0.0
    )

    outlier_penalty = min(
        20.0,
        mean_outlier_rate * 100.0
    )

    # --------------------------------------------------------
    # Categorical inconsistency
    # --------------------------------------------------------

    categorical_columns = (
        df.select_dtypes(
            include=[
                "object",
                "string",
                "category",
            ]
        )
        .columns
        .tolist()
    )

    inconsistent_columns = 0

    for column in categorical_columns:

        series = (
            df[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if len(series) < 2:
            continue

        if (
            series.str.casefold().nunique()
            <
            series.nunique()
        ):

            inconsistent_columns += 1

    categorical_penalty = min(
        10.0,
        safe_ratio(
            inconsistent_columns,
            columns
        ) * 100.0
    )

    # --------------------------------------------------------
    # Numeric-looking text
    # --------------------------------------------------------

    numeric_text_columns = 0

    for column in categorical_columns:

        series = (
            df[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if len(series) < 5:
            continue

        converted = pd.to_numeric(
            series.str.replace(
                ",",
                "",
                regex=False
            ),
            errors="coerce"
        )

        if (
            converted.notna().mean()
            >= 0.90
        ):

            numeric_text_columns += 1

    numeric_text_penalty = min(
        10.0,
        safe_ratio(
            numeric_text_columns,
            columns
        ) * 100.0
    )

    # --------------------------------------------------------
    # Classification imbalance
    # --------------------------------------------------------

    imbalance_penalty = 0.0

    if target in df.columns:

        target_values = (
            df[target]
            .dropna()
        )

        counts = (
            target_values
            .value_counts()
        )

        if len(counts) >= 2:

            ratio = (
                counts.min()
                /
                counts.max()
            )

            imbalance_penalty = min(
                20.0,
                max(
                    0.0,
                    (0.5 - ratio) * 40.0
                )
            )

    # --------------------------------------------------------
    # Final score
    # --------------------------------------------------------

    score = (
        100.0
        - missing_penalty
        - duplicate_penalty
        - outlier_penalty
        - categorical_penalty
        - numeric_text_penalty
        - imbalance_penalty
    )

    return float(
        np.clip(
            score,
            0.0,
            100.0
        )
    )


# ============================================================
# CORRUPTION FUNCTIONS
# ============================================================

def inject_missing(
    df,
    target,
    rate,
    rng
):

    result = df.copy()

    columns = [
        c
        for c in result.columns
        if c != target
    ]

    if not columns:
        return result

    total_cells = (
        len(result)
        *
        len(columns)
    )

    number = int(
        total_cells * rate
    )

    if number <= 0:
        return result

    positions = rng.choice(
        total_cells,
        size=min(
            number,
            total_cells
        ),
        replace=False
    )

    for position in positions:

        column_index = (
            position
            //
            len(result)
        )

        row_index = (
            position
            %
            len(result)
        )

        column = columns[
            column_index
        ]

        result.iloc[
            row_index,
            result.columns.get_loc(
                column
            )
        ] = np.nan

    return result


def inject_duplicates(
    df,
    rate,
    rng
):

    result = df.copy()

    number = int(
        len(result) * rate
    )

    if number <= 0:
        return result

    number = min(
        number,
        len(result)
    )

    indices = rng.choice(
        len(result),
        size=number,
        replace=False
    )

    duplicates = (
        result.iloc[
            indices
        ]
        .copy()
    )

    return pd.concat(
        [
            result,
            duplicates
        ],
        ignore_index=True
    )


def inject_outliers(
    df,
    target,
    rng
):

    result = df.copy()

    columns = [
        c
        for c in result.select_dtypes(
            include=np.number
        ).columns
        if c != target
    ]

    for column in columns:

        # Convert to float before inserting
        # decimal outlier values.
        result[column] = (
            pd.to_numeric(
                result[column],
                errors="coerce"
            )
            .astype(float)
        )

        series = result[column]

        valid = (
            series
            .dropna()
            .index
        )

        if len(valid) < 10:
            continue

        number = max(
            1,
            int(len(valid) * 0.01)
        )

        number = min(
            number,
            len(valid)
        )

        selected = rng.choice(
            valid,
            size=number,
            replace=False
        )

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr <= 0:
            continue

        upper = (
            q3
            +
            1.5 * iqr
        )

        extreme = (
            upper
            +
            10.0 * iqr
        )

        result.loc[
            selected,
            column
        ] = float(extreme)

    return result


def inject_categorical_inconsistency(
    df,
    target,
    rng
):
    """
    Introduce formatting/case inconsistencies
    into a real categorical column.

    If the dataset contains no categorical
    columns, the dataset is returned unchanged.
    """

    result = df.copy()

    categorical_cols = [
        c
        for c in result.select_dtypes(
            include=[
                "object",
                "string",
                "category"
            ]
        ).columns
        if c != target
    ]

    # No categorical feature available.
    if not categorical_cols:
        return result

    column = rng.choice(
        categorical_cols
    )

    series = (
        result[column]
        .dropna()
        .astype(str)
    )

    if len(series) < 10:
        return result

    categories = series.unique()

    if len(categories) == 0:
        return result

    # Modify approximately 5% of rows.
    sample_size = max(
        1,
        min(
            len(result),
            int(len(result) * 0.05)
        )
    )

    sample_size = min(
        sample_size,
        len(result)
    )

    indices = rng.choice(
        result.index.to_numpy(),
        size=sample_size,
        replace=False
    )

    for idx in indices:

        value = result.at[
            idx,
            column
        ]

        if pd.isna(value):
            continue

        value = str(value)

        transformation = int(
            rng.integers(
                0,
                3
            )
        )

        if transformation == 0:

            new_value = value.lower()

        elif transformation == 1:

            new_value = value.upper()

        else:

            new_value = (
                " "
                + value
                + " "
            )

        result.at[
            idx,
            column
        ] = new_value

    return result


def inject_class_imbalance(
    df,
    target,
    rng
):

    result = df.copy()

    if target not in result.columns:
        return result

    counts = (
        result[target]
        .value_counts()
    )

    if len(counts) < 2:
        return result

    minority = counts.idxmin()

    indices = (
        result[
            result[target]
            ==
            minority
        ]
        .index
        .to_numpy()
    )

    if len(indices) < 2:
        return result

    number = max(
        1,
        int(len(indices) * 0.50)
    )

    number = min(
        number,
        len(indices) - 1
    )

    if number <= 0:
        return result

    remove = rng.choice(
        indices,
        size=number,
        replace=False
    )

    return (
        result
        .drop(remove)
        .reset_index(drop=True)
    )


# ============================================================
# CHECK WHETHER A SCENARIO IS APPLICABLE
# ============================================================

def scenario_is_applicable(
    df,
    target,
    scenario
):
    """
    Some corruption types require particular
    data structures.

    We do not create fake examples when the
    original dataset cannot support the scenario.
    """

    if scenario == "categorical_inconsistency":

        categorical_columns = (
            df.select_dtypes(
                include=[
                    "object",
                    "string",
                    "category"
                ]
            )
            .columns
            .tolist()
        )

        categorical_columns = [
            c
            for c in categorical_columns
            if c != target
        ]

        return len(categorical_columns) > 0

    if scenario == "outliers":

        numeric_columns = [
            c
            for c in df.select_dtypes(
                include=np.number
            ).columns
            if c != target
        ]

        return len(numeric_columns) > 0

    if scenario == "duplicates_5":

        return len(df) >= 20

    if scenario == "class_imbalance":

        if target not in df.columns:
            return False

        return (
            df[target]
            .dropna()
            .nunique()
            >= 2
        )

    return True


# ============================================================
# CREATE ONE TRAINING EXAMPLE
# ============================================================

def create_example(
    dataset_name,
    df,
    target,
    corruption,
    rng
):

    corrupted = df.copy()

    # --------------------------------------------------------
    # Clean
    # --------------------------------------------------------

    if corruption == "clean":

        pass

    # --------------------------------------------------------
    # Missing 2%
    # --------------------------------------------------------

    elif corruption == "missing_2":

        corrupted = inject_missing(
            corrupted,
            target,
            0.02,
            rng
        )

    # --------------------------------------------------------
    # Missing 5%
    # --------------------------------------------------------

    elif corruption == "missing_5":

        corrupted = inject_missing(
            corrupted,
            target,
            0.05,
            rng
        )

    # --------------------------------------------------------
    # Missing 10%
    # --------------------------------------------------------

    elif corruption == "missing_10":

        corrupted = inject_missing(
            corrupted,
            target,
            0.10,
            rng
        )

    # --------------------------------------------------------
    # Duplicates
    # --------------------------------------------------------

    elif corruption == "duplicates_5":

        corrupted = inject_duplicates(
            corrupted,
            0.05,
            rng
        )

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    elif corruption == "outliers":

        corrupted = inject_outliers(
            corrupted,
            target,
            rng
        )

    # --------------------------------------------------------
    # Categorical inconsistency
    # --------------------------------------------------------

    elif corruption == "categorical_inconsistency":

        corrupted = (
            inject_categorical_inconsistency(
                corrupted,
                target,
                rng
            )
        )

    # --------------------------------------------------------
    # Class imbalance
    # --------------------------------------------------------

    elif corruption == "class_imbalance":

        corrupted = inject_class_imbalance(
            corrupted,
            target,
            rng
        )

    # --------------------------------------------------------
    # Missing + outliers
    # --------------------------------------------------------

    elif corruption == "missing_plus_outliers":

        corrupted = inject_missing(
            corrupted,
            target,
            0.05,
            rng
        )

        corrupted = inject_outliers(
            corrupted,
            target,
            rng
        )

    # --------------------------------------------------------
    # Missing + duplicates
    # --------------------------------------------------------

    elif corruption == "missing_plus_duplicates":

        corrupted = inject_missing(
            corrupted,
            target,
            0.05,
            rng
        )

        corrupted = inject_duplicates(
            corrupted,
            0.05,
            rng
        )

    # --------------------------------------------------------
    # Multiple issues
    # --------------------------------------------------------

    elif corruption == "multiple_issues":

        corrupted = inject_missing(
            corrupted,
            target,
            0.05,
            rng
        )

        corrupted = inject_duplicates(
            corrupted,
            0.05,
            rng
        )

        corrupted = inject_outliers(
            corrupted,
            target,
            rng
        )

        corrupted = inject_class_imbalance(
            corrupted,
            target,
            rng
        )

    else:

        raise ValueError(
            f"Unknown corruption: {corruption}"
        )

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    features = extract_finance_features(
        corrupted,
        task="Classification",
        target=target
    )

    # ========================================================
    # QUALITY LABEL
    # ========================================================

    quality_score = calculate_quality_score(
        corrupted,
        target
    )

    row = {
        "source_dataset": dataset_name,
        "corruption_type": corruption,
        "quality_score": quality_score,
    }

    for feature in FEATURE_NAMES:

        row[feature] = (
            features[feature]
        )

    return row


# ============================================================
# MAIN
# ============================================================

def main():

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    OUTPUT_DIR.mkdir(
        exist_ok=True
    )

    all_rows = []

    scenarios = [
        "clean",
        "missing_2",
        "missing_5",
        "missing_10",
        "duplicates_5",
        "outliers",
        "categorical_inconsistency",
        "class_imbalance",
        "missing_plus_outliers",
        "missing_plus_duplicates",
        "multiple_issues",
    ]

    print("=" * 70)

    print(
        "DATASET DOCTOR - PHASE 2.3"
    )

    print(
        "Multi-Dataset Finance Training Corpus"
    )

    print("=" * 70)

    # ========================================================
    # PROCESS EACH DATASET
    # ========================================================

    for config in DATASETS:

        print(
            "\n"
            + "-"
            * 70
        )

        print(
            f"Dataset: "
            f"{config['name']}"
        )

        df = load_csv(
            config["path"]
        )

        target = config["target"]

        print(
            f"Rows: {len(df)}"
        )

        print(
            f"Columns: "
            f"{len(df.columns)}"
        )

        print(
            f"Target: {target}"
        )

        if target not in df.columns:

            raise ValueError(
                f"Target '{target}' "
                f"not found in "
                f"{config['name']}"
            )

        # ====================================================
        # SCENARIOS
        # ====================================================

        for scenario in scenarios:

            # ------------------------------------------------
            # Skip scenarios that cannot exist in this
            # particular dataset.
            # ------------------------------------------------

            if not scenario_is_applicable(
                df,
                target,
                scenario
            ):

                print(
                    f"  Skipping: "
                    f"{scenario} "
                    f"(not applicable)"
                )

                continue

            print(
                f"  Generating: "
                f"{scenario}"
            )

            # ------------------------------------------------
            # Multiple variants
            # ------------------------------------------------

            for variant in range(
                VARIANTS_PER_SCENARIO
            ):

                row = create_example(
                    config["name"],
                    df,
                    target,
                    scenario,
                    rng
                )

                row["variant"] = (
                    variant + 1
                )

                all_rows.append(
                    row
                )

    # ========================================================
    # BUILD FINAL DATAFRAME
    # ========================================================

    if not all_rows:

        raise RuntimeError(
            "No training examples were generated."
        )

    training_df = pd.DataFrame(
        all_rows
    )

    # ========================================================
    # VALIDATE FEATURE SCHEMA
    # ========================================================

    feature_columns = [
        c
        for c in training_df.columns
        if c in FEATURE_NAMES
    ]

    if len(feature_columns) != len(
        FEATURE_NAMES
    ):

        missing_features = [
            feature
            for feature in FEATURE_NAMES
            if feature
            not in training_df.columns
        ]

        raise RuntimeError(
            "Feature schema mismatch.\n"
            f"Missing features: "
            f"{missing_features}"
        )

    # ========================================================
    # VALIDATE NUMERICAL FEATURES
    # ========================================================

    X = (
        training_df[
            FEATURE_NAMES
        ]
        .to_numpy(
            dtype=float
        )
    )

    if np.isnan(X).any():

        raise RuntimeError(
            "NaN found in training features."
        )

    if not np.isfinite(X).all():

        raise RuntimeError(
            "Infinity found in "
            "training features."
        )

    # ========================================================
    # SAVE
    # ========================================================

    training_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "MULTI-DATASET TRAINING CORPUS CREATED"
    )

    print("=" * 70)

    print(
        f"Datasets: "
        f"{training_df['source_dataset'].nunique()}"
    )

    print(
        f"Examples: "
        f"{len(training_df)}"
    )

    print(
        f"Features: "
        f"{len(FEATURE_NAMES)}"
    )

    print(
        f"Saved: "
        f"{OUTPUT_FILE}"
    )

    print(
        "\nExamples per dataset:"
    )

    print(
        training_df[
            "source_dataset"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nExamples per corruption type:"
    )

    print(
        training_df[
            "corruption_type"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nQuality scores:"
    )

    print(
        training_df[
            [
                "source_dataset",
                "corruption_type",
                "quality_score"
            ]
        ]
        .to_string(
            index=False
        )
    )

    print(
        "\n✓ Finance datasets processed"
    )

    print(
        "✓ Fixed 32-feature schema"
    )

    print(
        "✓ No NaN features"
    )

    print(
        "✓ No infinite features"
    )

    print(
        "✓ Dataset identity preserved"
    )

    print(
        "✓ Dataset-specific scenarios handled safely"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()