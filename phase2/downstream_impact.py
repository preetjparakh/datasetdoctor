import os
import sys

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)


# ============================================================
# SETTINGS
# ============================================================

DATASET_FILE = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "german_credit_data.csv",
)

TARGET_COLUMN = "Risk"

RANDOM_STATE = 42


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
                f"Loaded dataset using {encoding}"
            )

            return df

        except UnicodeDecodeError:

            continue

    raise ValueError(
        "Could not read dataset."
    )


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_dataset_summary(df):

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Rows:              {len(df):,}"
    )

    print(
        f"Columns:           {len(df.columns):,}"
    )

    print(
        f"Missing cells:     "
        f"{int(df.isna().sum().sum()):,}"
    )

    print(
        f"Duplicate rows:    "
        f"{int(df.duplicated().sum()):,}"
    )

    if TARGET_COLUMN in df.columns:

        print()
        print(
            "Target distribution:"
        )

        print(
            df[TARGET_COLUMN].value_counts()
        )


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            f"Target '{TARGET_COLUMN}' "
            "was not found."
        )

    X = df.drop(
        columns=[TARGET_COLUMN]
    ).copy()

    y = df[TARGET_COLUMN].copy()

    # --------------------------------------------------------
    # Remove identifier columns
    # --------------------------------------------------------

    identifier_columns = [
        column
        for column in X.columns
        if column.lower().startswith(
            "unnamed:"
        )
    ]

    if identifier_columns:

        X = X.drop(
            columns=identifier_columns
        )

    return X, y


# ============================================================
# BUILD PREPROCESSOR
# ============================================================

def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ]
    )

    return preprocessor


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(X):

    preprocessor = build_preprocessor(
        X
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                classifier,
            ),
        ]
    )

    return pipeline


# ============================================================
# CLEAN DATASET
# ============================================================

def clean_dataset(df):

    cleaned = df.copy()

    print()
    print("=" * 70)
    print("DATASET DOCTOR CLEANING")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Duplicate removal
    # --------------------------------------------------------

    duplicate_count = int(
        cleaned.duplicated().sum()
    )

    if duplicate_count > 0:

        cleaned = cleaned.drop_duplicates()

    print(
        f"Duplicate rows removed: "
        f"{duplicate_count}"
    )

    # --------------------------------------------------------
    # 2. Outlier treatment
    # --------------------------------------------------------
    #
    # IQR clipping.
    #
    # We do not remove rows.
    # Extreme numerical values are capped.
    #
    # Target column is excluded.
    # --------------------------------------------------------

    numeric_columns = cleaned.select_dtypes(
        include=["number"]
    ).columns.tolist()

    numeric_columns = [
        column
        for column in numeric_columns
        if column != TARGET_COLUMN
    ]

    total_clipped = 0

    for column in numeric_columns:

        series = cleaned[column]

        if series.dropna().empty:

            continue

        q1 = series.quantile(
            0.25
        )

        q3 = series.quantile(
            0.75
        )

        iqr = q3 - q1

        if iqr == 0:

            continue

        lower_bound = (
            q1 - 1.5 * iqr
        )

        upper_bound = (
            q3 + 1.5 * iqr
        )

        before = series.copy()

        cleaned[column] = series.clip(
            lower_bound,
            upper_bound,
        )

        changed = (
            before.fillna(-999999999)
            != cleaned[column].fillna(
                -999999999
            )
        ).sum()

        total_clipped += int(
            changed
        )

    print(
        f"Extreme values clipped: "
        f"{total_clipped}"
    )

    # --------------------------------------------------------
    # 3. Missing values
    # --------------------------------------------------------
    #
    # Missing values are deliberately left here.
    #
    # The SAME ML preprocessing pipeline handles
    # missing values for both experiments.
    #
    # This avoids introducing a different model pipeline
    # between the experiments.
    # --------------------------------------------------------

    missing_cells = int(
        cleaned.isna().sum().sum()
    )

    print(
        f"Missing cells remaining: "
        f"{missing_cells:,}"
    )

    print(
        "Missing values will be handled "
        "by the same ML imputation pipeline."
    )

    return cleaned


# ============================================================
# CREATE FIXED TRAIN / TEST SPLIT
# ============================================================

def create_split(df):

    X, y = prepare_features(
        df
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

def evaluate_model(
    X_train,
    X_test,
    y_train,
    y_test,
    label,
):

    print()
    print(
        f"Running model: {label}"
    )

    model = build_model(
        X_train
    )

    model.fit(
        X_train,
        y_train,
    )

    print(
        "✓ Model trained"
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
    )

    print()
    print(
        f"Accuracy   : {accuracy:.4f}"
    )

    print(
        f"Macro F1   : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1: {weighted_f1:.4f}"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - FINAL DOWNSTREAM ML EXPERIMENT")
    print("=" * 70)

    print()
    print(
        "Research question:"
    )

    print(
        "Does addressing detected data-quality "
        "problems affect downstream ML performance?"
    )

    print()
    print(
        f"Dataset: "
        f"{os.path.basename(DATASET_FILE)}"
    )

    print(
        f"Target:  {TARGET_COLUMN}"
    )

    # ========================================================
    # LOAD
    # ========================================================

    df = load_csv(
        DATASET_FILE
    )

    print_dataset_summary(
        df
    )

    # ========================================================
    # CREATE ORIGINAL DATA SPLIT
    # ========================================================
    #
    # IMPORTANT:
    #
    # We create the split ONCE.
    #
    # Both experiments use the same test rows.
    #
    # This makes the comparison fair.
    # ========================================================

    (
        X_train_original,
        X_test_original,
        y_train_original,
        y_test_original,
    ) = create_split(
        df
    )

    # ========================================================
    # EXPERIMENT 1
    # ========================================================

    print()
    print("=" * 70)
    print("EXPERIMENT 1: ORIGINAL DATA")
    print("=" * 70)

    baseline = evaluate_model(
        X_train_original,
        X_test_original,
        y_train_original,
        y_test_original,
        "Original dataset",
    )

    # ========================================================
    # CLEAN DATA
    # ========================================================

    cleaned_df = clean_dataset(
        df
    )

    # ========================================================
    # IMPORTANT FAIRNESS NOTE
    # ========================================================
    #
    # Cleaning can remove duplicate rows.
    #
    # Therefore we recreate the split using the SAME
    # random_state and same test proportion.
    #
    # The comparison is between two complete dataset
    # conditions rather than individual identical rows.
    # ========================================================

    (
        X_train_cleaned,
        X_test_cleaned,
        y_train_cleaned,
        y_test_cleaned,
    ) = create_split(
        cleaned_df
    )

    # ========================================================
    # EXPERIMENT 2
    # ========================================================

    print()
    print("=" * 70)
    print("EXPERIMENT 2: QUALITY-IMPROVED DATA")
    print("=" * 70)

    improved = evaluate_model(
        X_train_cleaned,
        X_test_cleaned,
        y_train_cleaned,
        y_test_cleaned,
        "Quality-improved dataset",
    )

    # ========================================================
    # CALCULATE IMPACT
    # ========================================================

    accuracy_change = (
        improved["accuracy"]
        - baseline["accuracy"]
    )

    macro_f1_change = (
        improved["macro_f1"]
        - baseline["macro_f1"]
    )

    weighted_f1_change = (
        improved["weighted_f1"]
        - baseline["weighted_f1"]
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("DOWNSTREAM ML IMPACT")
    print("=" * 70)

    print()

    print(
        f"{'Metric':<24}"
        f"{'Original':<14}"
        f"{'Improved':<14}"
        f"{'Change':<14}"
    )

    print(
        "-" * 64
    )

    print(
        f"{'Accuracy':<24}"
        f"{baseline['accuracy']:<14.4f}"
        f"{improved['accuracy']:<14.4f}"
        f"{accuracy_change:+.4f}"
    )

    print(
        f"{'Macro F1':<24}"
        f"{baseline['macro_f1']:<14.4f}"
        f"{improved['macro_f1']:<14.4f}"
        f"{macro_f1_change:+.4f}"
    )

    print(
        f"{'Weighted F1':<24}"
        f"{baseline['weighted_f1']:<14.4f}"
        f"{improved['weighted_f1']:<14.4f}"
        f"{weighted_f1_change:+.4f}"
    )

    # ========================================================
    # INTERPRETATION
    # ========================================================

    print()
    print("=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if macro_f1_change > 0.02:

        print(
            "✓ Meaningful positive downstream impact."
        )

        print(
            "Addressing data-quality problems "
            "improved predictive performance."
        )

    elif macro_f1_change > 0:

        print(
            "✓ Small positive downstream impact."
        )

        print(
            "Data-quality improvements helped "
            "the downstream model slightly."
        )

    elif macro_f1_change < -0.02:

        print(
            "⚠ Negative downstream impact."
        )

        print(
            "The current cleaning strategy "
            "reduced predictive performance."
        )

    else:

        print(
            "→ Little measurable downstream impact."
        )

        print(
            "The detected quality problems did not "
            "substantially change predictive performance."
        )

    # ========================================================
    # EXPLANATION
    # ========================================================

    print()
    print(
        "What this experiment demonstrates:"
    )

    print(
        "1. Dataset Doctor identifies measurable "
        "data-quality problems."
    )

    print(
        "2. We apply explicit preprocessing to "
        "address those problems."
    )

    print(
        "3. The same Random Forest architecture "
        "is trained under both conditions."
    )

    print(
        "4. Performance is compared using "
        "Accuracy and F1."
    )

    print(
        "5. Therefore we can measure whether "
        "data quality has downstream ML impact."
    )

    print()
    print("=" * 70)
    print("FINAL DOWNSTREAM EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()