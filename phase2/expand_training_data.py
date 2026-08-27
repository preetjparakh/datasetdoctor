import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = os.path.join(
    "phase2_training_data",
    "finance_training_dataset_multi.csv"
)

OUTPUT_DIR = "phase2_training_data"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "finance_training_dataset_expanded.csv"
)

RANDOM_SEED = 42

# Number of synthetic variations created for each
# original training example.
AUGMENTATIONS_PER_ROW = 10


# ============================================================
# FEATURE GROUPS
# ============================================================

# Features representing proportions / rates.
RATE_FEATURES = [
    "numeric_ratio",
    "categorical_ratio",
    "feature_to_row_ratio",
    "missing_rate",
    "duplicate_rate",
    "constant_column_ratio",
    "outlier_rate",
    "numeric_text_ratio",
    "categorical_inconsistency_ratio",
    "mean_numeric_unique_ratio",
    "mean_categorical_unique_ratio",
    "target_missing_rate",
    "target_unique_ratio",
    "class_imbalance_ratio",
]

# Binary semantic features should NOT be randomly changed.
BINARY_FEATURES = [
    "income_feature_present",
    "age_feature_present",
    "loan_feature_present",
    "credit_feature_present",
    "debt_feature_present",
    "employment_feature_present",
    "transaction_feature_present",
    "interest_feature_present",
    "term_feature_present",
    "customer_feature_present",
    "target_present",
]

# Features where adding random noise would be misleading.
STRUCTURAL_FEATURES = [
    "row_count",
    "column_count",
    "log_row_count",
    "mean_categorical_cardinality",
    "mean_numeric_skew_abs",
    "target_class_count",
    "target_skew",
]


# ============================================================
# HELPERS
# ============================================================

def clamp(value, lower=0.0, upper=1.0):
    return max(lower, min(upper, value))


def add_small_noise(value, scale, rng):
    noise = rng.normal(0.0, scale)
    return float(value + noise)


def augment_row(row, rng):
    """
    Create one controlled feature-space variation.

    The variation is deliberately small so that the new
    example remains close to the original dataset.
    """

    new_row = row.copy()

    # --------------------------------------------------------
    # Rate features
    # --------------------------------------------------------

    for feature in RATE_FEATURES:

        if feature not in new_row:
            continue

        original_value = float(new_row[feature])

        # Noise becomes smaller for very small values.
        noise_scale = max(
            0.001,
            abs(original_value) * 0.03
        )

        value = add_small_noise(
            original_value,
            noise_scale,
            rng
        )

        new_row[feature] = clamp(value)


    # --------------------------------------------------------
    # Numeric distribution features
    # --------------------------------------------------------

    if "mean_numeric_skew_abs" in new_row:
        value = float(new_row["mean_numeric_skew_abs"])

        noise = rng.normal(
            0,
            max(0.005, abs(value) * 0.02)
        )

        new_row["mean_numeric_skew_abs"] = max(
            0.0,
            value + noise
        )


    if "mean_categorical_cardinality" in new_row:
        value = float(
            new_row["mean_categorical_cardinality"]
        )

        if value > 0:
            noise = rng.normal(
                0,
                max(0.1, value * 0.02)
            )

            new_row["mean_categorical_cardinality"] = max(
                0.0,
                value + noise
            )


    if "target_skew" in new_row:
        value = float(new_row["target_skew"])

        noise = rng.normal(
            0,
            max(0.005, abs(value) * 0.02)
        )

        new_row["target_skew"] = value + noise


    # --------------------------------------------------------
    # Quality score
    # --------------------------------------------------------
    #
    # We intentionally keep the original quality label.
    #
    # Why?
    #
    # The feature perturbation is very small and represents
    # a nearby version of the same underlying dataset state.
    #
    # We do NOT invent a new quality score using a guessed
    # formula.
    # --------------------------------------------------------

    return new_row


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 2.4")
    print("Training Corpus Expansion")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Training corpus not found:\n{INPUT_FILE}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load corpus
    # --------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    print()
    print("Original training corpus:")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required_columns = [
        "source_dataset",
        "corruption_type",
        "quality_score",
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    # --------------------------------------------------------
    # Identify feature columns
    # --------------------------------------------------------

    metadata_columns = [
        "source_dataset",
        "corruption_type",
        "quality_score",
    ]

    feature_columns = [
        column
        for column in df.columns
        if column not in metadata_columns
    ]

    print()
    print(
        f"Feature columns detected: {len(feature_columns)}"
    )

    # --------------------------------------------------------
    # Validate feature matrix
    # --------------------------------------------------------

    feature_matrix = df[feature_columns]

    if feature_matrix.isna().any().any():

        raise ValueError(
            "Training data contains NaN feature values."
        )

    if not np.isfinite(
        feature_matrix.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Training data contains infinite feature values."
        )

    # --------------------------------------------------------
    # Random generator
    # --------------------------------------------------------

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    augmented_rows = []

    # --------------------------------------------------------
    # Generate variations
    # --------------------------------------------------------

    print()
    print(
        f"Generating {AUGMENTATIONS_PER_ROW} "
        f"variations per original example..."
    )

    for index, row in df.iterrows():

        for variation in range(
            AUGMENTATIONS_PER_ROW
        ):

            new_row = augment_row(
                row,
                rng
            )

            # Keep metadata unchanged.
            new_row["source_dataset"] = (
                row["source_dataset"]
            )

            new_row["corruption_type"] = (
                row["corruption_type"]
            )

            new_row["quality_score"] = (
                row["quality_score"]
            )

            augmented_rows.append(new_row)


    # --------------------------------------------------------
    # Convert to DataFrame
    # --------------------------------------------------------

    augmented_df = pd.DataFrame(
        augmented_rows
    )

    # --------------------------------------------------------
    # Mark augmented examples
    # --------------------------------------------------------

    df = df.copy()

    df["is_augmented"] = 0

    augmented_df["is_augmented"] = 1

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    final_df = pd.concat(
        [
            df,
            augmented_df
        ],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    final_feature_columns = [
        column
        for column in feature_columns
        if column in final_df.columns
    ]

    final_features = final_df[
        final_feature_columns
    ]

    if final_features.isna().any().any():

        raise ValueError(
            "Final dataset contains NaN values."
        )

    if not np.isfinite(
        final_features.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Final dataset contains infinite values."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("EXPANDED TRAINING CORPUS CREATED")
    print("=" * 70)

    print(
        f"Original examples: {len(df)}"
    )

    print(
        f"Generated examples: {len(augmented_df)}"
    )

    print(
        f"Final examples: {len(final_df)}"
    )

    print(
        f"Features: {len(feature_columns)}"
    )

    print()
    print("Examples by dataset:")

    print(
        final_df[
            "source_dataset"
        ].value_counts()
    )

    print()
    print("Examples by corruption type:")

    print(
        final_df[
            "corruption_type"
        ].value_counts()
    )

    print()
    print("Augmented examples:")

    print(
        final_df[
            "is_augmented"
        ].value_counts()
    )

    print()
    print(f"Saved:")
    print(OUTPUT_FILE)

    print()
    print("✓ No NaN features")
    print("✓ No infinite features")
    print("✓ Fixed feature schema")
    print("✓ Original examples preserved")
    print("✓ Synthetic variations marked")
    print("✓ Training corpus expansion complete")


if __name__ == "__main__":
    main()