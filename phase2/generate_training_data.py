import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Import our finance feature extractor
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)

from phase2.feature_extractor import (
    FEATURE_NAMES,
    extract_finance_features,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

DATASET_PATH = (
    r"C:\Users\I Am Winner\Desktop\preet\projects"
    r"\original.csv"
)

TARGET_COLUMN = "default"

TASK = "Classification"

OUTPUT_DIR = Path("phase2_training_data")

FEATURES_FILE = (
    OUTPUT_DIR / "finance_training_dataset.csv"
)

METADATA_FILE = (
    OUTPUT_DIR / "training_metadata.csv"
)


# ============================================================
# LOAD DATASET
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
                encoding=encoding,
            )

            print(
                f"Loaded dataset using encoding={encoding}"
            )

            return df

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "Could not read the dataset."
    )


# ============================================================
# QUALITY SCORE
# ============================================================

def calculate_quality_score(
    df,
    issue_penalty=0.0,
):
    """
    Create a simple transparent training label.

    This is NOT our final ML model.

    It is only a way to create initial supervised
    training labels from controlled corruptions.

    The score starts at 100 and applies penalties for:
      - missing values
      - duplicates
      - outliers
      - categorical inconsistency
      - numeric-looking text
      - severe class imbalance

    The final score is clipped to [0, 100].
    """

    rows = len(df)
    columns = len(df.columns)

    if rows == 0 or columns == 0:
        return 0.0

    total_cells = rows * columns

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_rate = (
        df.isna().sum().sum()
        / total_cells
    )

    missing_penalty = (
        min(
            30.0,
            missing_rate * 120.0
        )
    )

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    duplicate_rate = (
        df.duplicated().mean()
    )

    duplicate_penalty = (
        min(
            15.0,
            duplicate_rate * 100.0
        )
    )

    # --------------------------------------------------------
    # Numeric outliers
    # --------------------------------------------------------

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    outlier_rates = []

    for column in numeric_columns:

        if column == TARGET_COLUMN:
            continue

        series = pd.to_numeric(
            df[column],
            errors="coerce",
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

        outlier_rate = (
            (
                (series < lower)
                | (series > upper)
            ).mean()
        )

        outlier_rates.append(
            outlier_rate
        )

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

    categorical_columns = df.select_dtypes(
        include=[
            "object",
            "string",
            "category",
        ]
    ).columns.tolist()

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

        normalized = (
            series.str.casefold()
        )

        if (
            normalized.nunique()
            < series.nunique()
        ):
            inconsistent_columns += 1

    categorical_penalty = min(
        10.0,
        (
            safe_ratio(
                inconsistent_columns,
                columns
            )
            * 100.0
        )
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
                regex=False,
            ),
            errors="coerce",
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

    if (
        TARGET_COLUMN in df.columns
        and df[TARGET_COLUMN].notna().sum() > 0
    ):

        counts = (
            df[TARGET_COLUMN]
            .dropna()
            .value_counts()
        )

        if len(counts) >= 2:

            ratio = (
                counts.min()
                / counts.max()
            )

            # 0.5 or better = no penalty.
            # Below 0.5 increasingly reduces readiness.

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
        - issue_penalty
    )

    return float(
        np.clip(
            score,
            0.0,
            100.0,
        )
    )


def safe_ratio(a, b):
    if b == 0:
        return 0.0

    return float(a / b)


# ============================================================
# CORRUPTION FUNCTIONS
# ============================================================

def inject_missing_values(
    df,
    rate,
    rng,
):
    """
    Add missing values to feature columns.

    Target column is protected because we don't want
    missing-value corruption to simultaneously destroy
    the training target.
    """

    result = df.copy()

    candidate_columns = [
        column
        for column in result.columns
        if column != TARGET_COLUMN
    ]

    if not candidate_columns:
        return result

    total_cells = (
        len(result)
        * len(candidate_columns)
    )

    number_to_corrupt = int(
        total_cells * rate
    )

    if number_to_corrupt <= 0:
        return result

    flat_indices = rng.choice(
        total_cells,
        size=min(
            number_to_corrupt,
            total_cells,
        ),
        replace=False,
    )

    for flat_index in flat_indices:

        column_index = (
            flat_index
            // len(result)
        )

        row_index = (
            flat_index
            % len(result)
        )

        column = candidate_columns[
            column_index
        ]

        result.iloc[
            row_index,
            result.columns.get_loc(column)
        ] = np.nan

    return result


def inject_duplicates(
    df,
    rate,
    rng,
):
    """
    Add duplicate rows.

    The resulting dataset becomes larger.
    """

    result = df.copy()

    number_to_duplicate = int(
        len(result) * rate
    )

    if number_to_duplicate <= 0:
        return result

    indices = rng.choice(
        len(result),
        size=number_to_duplicate,
        replace=False,
    )

    duplicate_rows = (
        result.iloc[indices]
        .copy()
    )

    result = pd.concat(
        [
            result,
            duplicate_rows,
        ],
        ignore_index=True,
    )

    return result


def inject_outliers(
    df,
    multiplier,
    rng,
):
    """
    Replace a small number of numeric feature values
    with extreme values.

    Target column is protected.

    Important:
    The temporary copy of each numeric column is converted
    to float before inserting the generated outlier. This
    avoids pandas 3.x errors when an int64 column receives
    a decimal value.
    """

    result = df.copy()

    numeric_columns = [
        column
        for column in result.select_dtypes(
            include=np.number
        ).columns
        if column != TARGET_COLUMN
    ]

    if not numeric_columns:
        return result

    for column in numeric_columns:

        # Convert only the corrupted copy to float.
        # The original CSV is never modified.
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        ).astype(float)

        series = result[column]

        valid_indices = (
            series.dropna().index
        )

        if len(valid_indices) < 10:
            continue

        number_to_change = max(
            1,
            int(len(valid_indices) * 0.01)
        )

        selected = rng.choice(
            valid_indices,
            size=number_to_change,
            replace=False,
        )

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if not np.isfinite(iqr) or iqr <= 0:
            continue

        upper = q3 + 1.5 * iqr

        extreme_value = (
            upper + multiplier * iqr
        )

        if not np.isfinite(extreme_value):
            continue

        result.loc[
            selected,
            column
        ] = float(extreme_value)

    return result

def inject_categorical_inconsistency(
    df,
    rng,
):
    """
    Change the representation of values in a categorical
    column without changing their semantic meaning.

    Example:
        approved -> APPROVED
        Mumbai   -> mumbai
    """

    result = df.copy()

    categorical_columns = [
        column
        for column in result.select_dtypes(
            include=[
                "object",
                "string",
                "category",
            ]
        ).columns
        if column != TARGET_COLUMN
    ]

    if not categorical_columns:
        return result

    column = categorical_columns[
        int(rng.integers(0, len(categorical_columns)))
    ]

    values = (
        result[column]
        .dropna()
        .astype(str)
    )

    if len(values) == 0:
        return result

    unique_values = values.unique()

    if len(unique_values) == 0:
        return result

    selected_value = unique_values[
        int(rng.integers(0, len(unique_values)))
    ]

    mask = (
        result[column]
        .astype(str)
        == selected_value
    )

    result.loc[
        mask,
        column
    ] = selected_value.upper()

    return result


def inject_class_imbalance(
    df,
    rng,
):
    """
    Increase class imbalance by removing a portion of the
    minority class.

    This is only used for classification.
    """

    if TARGET_COLUMN not in df.columns:
        return df.copy()

    result = df.copy()

    counts = (
        result[TARGET_COLUMN]
        .value_counts()
    )

    if len(counts) < 2:
        return result

    minority_class = counts.idxmin()

    minority_indices = (
        result[
            result[TARGET_COLUMN]
            == minority_class
        ].index.to_numpy()
    )

    if len(minority_indices) < 2:
        return result

    # Remove about half of the minority examples.
    remove_count = max(
        1,
        int(len(minority_indices) * 0.50)
    )

    remove_indices = rng.choice(
        minority_indices,
        size=remove_count,
        replace=False,
    )

    result = result.drop(
        index=remove_indices
    ).reset_index(
        drop=True
    )

    return result


# ============================================================
# BUILD ONE TRAINING EXAMPLE
# ============================================================

def create_example(
    name,
    df,
    corruption,
    rng,
):
    """
    Apply one corruption scenario, extract features,
    calculate the training label, and return one row.
    """

    corrupted = df.copy()

    issue_penalty = 0.0

    if corruption == "clean":

        pass

    elif corruption == "missing_2":

        corrupted = inject_missing_values(
            corrupted,
            rate=0.02,
            rng=rng,
        )

    elif corruption == "missing_5":

        corrupted = inject_missing_values(
            corrupted,
            rate=0.05,
            rng=rng,
        )

    elif corruption == "missing_10":

        corrupted = inject_missing_values(
            corrupted,
            rate=0.10,
            rng=rng,
        )

    elif corruption == "duplicates_5":

        corrupted = inject_duplicates(
            corrupted,
            rate=0.05,
            rng=rng,
        )

    elif corruption == "outliers":

        corrupted = inject_outliers(
            corrupted,
            multiplier=10.0,
            rng=rng,
        )

    elif corruption == "categorical_inconsistency":

        corrupted = inject_categorical_inconsistency(
            corrupted,
            rng=rng,
        )

    elif corruption == "class_imbalance":

        corrupted = inject_class_imbalance(
            corrupted,
            rng=rng,
        )

    elif corruption == "missing_plus_outliers":

        corrupted = inject_missing_values(
            corrupted,
            rate=0.05,
            rng=rng,
        )

        corrupted = inject_outliers(
            corrupted,
            multiplier=10.0,
            rng=rng,
        )

    elif corruption == "missing_plus_duplicates":

        corrupted = inject_missing_values(
            corrupted,
            rate=0.05,
            rng=rng,
        )

        corrupted = inject_duplicates(
            corrupted,
            rate=0.05,
            rng=rng,
        )

    elif corruption == "multiple_issues":

        corrupted = inject_missing_values(
            corrupted,
            rate=0.05,
            rng=rng,
        )

        corrupted = inject_duplicates(
            corrupted,
            rate=0.05,
            rng=rng,
        )

        corrupted = inject_outliers(
            corrupted,
            multiplier=10.0,
            rng=rng,
        )

        corrupted = inject_class_imbalance(
            corrupted,
            rng=rng,
        )

    else:

        raise ValueError(
            f"Unknown corruption: {corruption}"
        )

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    features = extract_finance_features(
        corrupted,
        task=TASK,
        target=TARGET_COLUMN,
    )

    # --------------------------------------------------------
    # Create label
    # --------------------------------------------------------

    quality_score = calculate_quality_score(
        corrupted,
        issue_penalty=issue_penalty,
    )

    row = {
        "source_dataset": name,
        "corruption_type": corruption,
        "quality_score": quality_score,
    }

    for feature_name in FEATURE_NAMES:
        row[feature_name] = features[
            feature_name
        ]

    return row


# ============================================================
# MAIN
# ============================================================

def main():


    np.random.seed(
        RANDOM_SEED
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 2.2")
    print("Finance Training Dataset Generator")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_csv(
        DATASET_PATH
    )

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print(
        f"Target: {TARGET_COLUMN}"
    )

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' "
            "was not found."
        )

    # --------------------------------------------------------
    # Scenarios
    # --------------------------------------------------------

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

    OUTPUT_DIR.mkdir(
        exist_ok=True
    )

    rows = []

    # --------------------------------------------------------
    # Generate examples
    # --------------------------------------------------------

    for scenario in scenarios:

        print(
            f"Generating: {scenario}"
        )

        row = create_example(
            name="original_credit_dataset",
            df=df,
            corruption=scenario,
            rng=rng,
        )

        rows.append(row)

    # --------------------------------------------------------
    # Convert to DataFrame
    # --------------------------------------------------------

    training_df = pd.DataFrame(
        rows
    )

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    expected_feature_count = len(
        FEATURE_NAMES
    )

    actual_feature_columns = [
        column
        for column in training_df.columns
        if column in FEATURE_NAMES
    ]

    if len(actual_feature_columns) != expected_feature_count:
        raise RuntimeError(
            "Feature schema mismatch."
        )

    if training_df[
        FEATURE_NAMES
    ].isna().any().any():

        raise RuntimeError(
            "Training features contain NaN."
        )

    if not np.isfinite(
        training_df[
            FEATURE_NAMES
        ].to_numpy()
    ).all():

        raise RuntimeError(
            "Training features contain "
            "infinite values."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    training_df.to_csv(
        FEATURES_FILE,
        index=False,
    )

    metadata = training_df[
        [
            "source_dataset",
            "corruption_type",
            "quality_score",
        ]
    ].copy()

    metadata.to_csv(
        METADATA_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TRAINING DATASET CREATED")
    print("=" * 70)

    print(
        f"Examples: {len(training_df)}"
    )

    print(
        f"Features: {expected_feature_count}"
    )

    print(
        f"Saved: {FEATURES_FILE}"
    )

    print(
        f"Metadata: {METADATA_FILE}"
    )

    print("\nQuality scores:")

    print(
        training_df[
            [
                "corruption_type",
                "quality_score",
            ]
        ].to_string(
            index=False
        )
    )

    print("\n✓ No missing feature values")
    print("✓ No infinite feature values")
    print("✓ Fixed feature schema")
    print("✓ Training labels generated")


if __name__ == "__main__":
    main()