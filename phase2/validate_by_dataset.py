import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)


from phase2.feature_extractor import FEATURE_NAMES


# ============================================================
# PATHS
# ============================================================

TRAINING_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_training_data",
    "finance_training_dataset_expanded.csv",
)

RESULT_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_training_data",
    "generalization_results.csv",
)


# ============================================================
# SETTINGS
# ============================================================

DATASET_COLUMN = "source_dataset"
TARGET_COLUMN = "quality_score"


# ============================================================
# LOAD TRAINING DATA
# ============================================================

def load_training_data():

    if not os.path.exists(TRAINING_FILE):

        raise FileNotFoundError(
            f"Training dataset not found:\n"
            f"{TRAINING_FILE}"
        )

    df = pd.read_csv(
        TRAINING_FILE
    )

    print(
        "Training corpus loaded:"
    )

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    return df


# ============================================================
# VALIDATE COLUMNS
# ============================================================

def validate_columns(df):

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing feature columns:\n"
            + "\n".join(missing_features)
        )

    if DATASET_COLUMN not in df.columns:

        raise ValueError(
            f"Missing dataset column: "
            f"{DATASET_COLUMN}"
        )

    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            f"Missing target column: "
            f"{TARGET_COLUMN}"
        )


# ============================================================
# GET DATASETS
# ============================================================

def get_datasets(df):

    datasets = sorted(
        df[DATASET_COLUMN]
        .dropna()
        .unique()
        .tolist()
    )

    if len(datasets) < 2:

        raise ValueError(
            "At least two datasets are required "
            "for dataset-level validation."
        )

    return datasets


# ============================================================
# RUN ONE HOLDOUT EXPERIMENT
# ============================================================

def run_experiment(
    df,
    test_dataset,
    datasets,
):

    # --------------------------------------------------------
    # Training datasets
    # --------------------------------------------------------

    train_datasets = [
        dataset
        for dataset in datasets
        if dataset != test_dataset
    ]

    # --------------------------------------------------------
    # Split by COMPLETE dataset
    # --------------------------------------------------------

    train_df = df[
        df[DATASET_COLUMN].isin(
            train_datasets
        )
    ].copy()

    test_df = df[
        df[DATASET_COLUMN] == test_dataset
    ].copy()

    if train_df.empty:

        raise ValueError(
            f"No training data available "
            f"for test dataset '{test_dataset}'."
        )

    if test_df.empty:

        raise ValueError(
            f"No testing data available "
            f"for dataset '{test_dataset}'."
        )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X_train = train_df[
        FEATURE_NAMES
    ]

    X_test = test_df[
        FEATURE_NAMES
    ]

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    y_train = train_df[
        TARGET_COLUMN
    ]

    y_test = test_df[
        TARGET_COLUMN
    ]

    # --------------------------------------------------------
    # Numerical validation
    # --------------------------------------------------------

    if not np.isfinite(
        X_train.to_numpy()
    ).all():

        raise ValueError(
            "Training features contain "
            "NaN or infinity."
        )

    if not np.isfinite(
        X_test.to_numpy()
    ).all():

        raise ValueError(
            "Testing features contain "
            "NaN or infinity."
        )

    if not np.isfinite(
        y_train.to_numpy()
    ).all():

        raise ValueError(
            "Training targets contain "
            "NaN or infinity."
        )

    if not np.isfinite(
        y_test.to_numpy()
    ).all():

        raise ValueError(
            "Testing targets contain "
            "NaN or infinity."
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
    )

    print()
    print(
        "Training Random Forest..."
    )

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    predictions = np.clip(
        predictions,
        0,
        100,
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    print()
    print("=" * 70)

    print(
        f"TEST DATASET: {test_dataset}"
    )

    print(
        "TRAINING DATASETS: "
        + ", ".join(train_datasets)
    )

    print("=" * 70)

    print(
        f"Training examples: "
        f"{len(train_df)}"
    )

    print(
        f"Testing examples: "
        f"{len(test_df)}"
    )

    print()

    print(
        f"MAE : {mae:.4f}"
    )

    print(
        f"RMSE: {rmse:.4f}"
    )

    print(
        f"R²  : {r2:.4f}"
    )

    # --------------------------------------------------------
    # Sample predictions
    # --------------------------------------------------------

    sample_count = min(
        10,
        len(y_test)
    )

    sample = pd.DataFrame(
        {
            "actual": y_test.values[:sample_count],
            "predicted": predictions[:sample_count],
        }
    )

    sample["error"] = (
        sample["predicted"]
        - sample["actual"]
    )

    print()

    print(
        "Sample predictions:"
    )

    print(
        sample.to_string(
            index=False
        )
    )

    return {
        "test_dataset": test_dataset,
        "training_datasets": ", ".join(
            train_datasets
        ),
        "train_examples": len(train_df),
        "test_examples": len(test_df),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 3.3")
    print("Dataset-Level Generalization Test")
    print("=" * 70)

    print()

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_training_data()

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_columns(
        df
    )

    # --------------------------------------------------------
    # Automatically discover datasets
    # --------------------------------------------------------

    datasets = get_datasets(
        df
    )

    print()

    print(
        "Datasets detected:"
    )

    for dataset in datasets:

        count = (
            df[DATASET_COLUMN] == dataset
        ).sum()

        print(
            f"  - {dataset}: "
            f"{count} examples"
        )

    print()

    print(
        f"Total datasets: "
        f"{len(datasets)}"
    )

    print()

    print(
        "Dataset distribution:"
    )

    print(
        df[
            DATASET_COLUMN
        ].value_counts()
    )

    # ========================================================
    # LEAVE-ONE-DATASET-OUT VALIDATION
    # ========================================================

    results = []

    for test_dataset in datasets:

        result = run_experiment(
            df,
            test_dataset,
            datasets,
        )

        results.append(
            result
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    results_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 70)
    print("GENERALIZATION SUMMARY")
    print("=" * 70)

    print(
        results_df[
            [
                "test_dataset",
                "mae",
                "rmse",
                "r2",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Mean metrics
    # --------------------------------------------------------

    mean_mae = results_df[
        "mae"
    ].mean()

    mean_rmse = results_df[
        "rmse"
    ].mean()

    mean_r2 = results_df[
        "r2"
    ].mean()

    print()

    print(
        f"Mean MAE : "
        f"{mean_mae:.4f}"
    )

    print(
        f"Mean RMSE: "
        f"{mean_rmse:.4f}"
    )

    print(
        f"Mean R²  : "
        f"{mean_r2:.4f}"
    )

    # --------------------------------------------------------
    # Best / worst dataset
    # --------------------------------------------------------

    best_dataset = results_df.loc[
        results_df["mae"].idxmin(),
        "test_dataset",
    ]

    worst_dataset = results_df.loc[
        results_df["mae"].idxmax(),
        "test_dataset",
    ]

    print()

    print(
        f"Best generalization: "
        f"{best_dataset}"
    )

    print(
        f"Worst generalization: "
        f"{worst_dataset}"
    )

    # ========================================================
    # INTERPRETATION
    # ========================================================

    print()
    print("=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if mean_r2 >= 0.80:

        print(
            "Strong cross-dataset generalization."
        )

    elif mean_r2 >= 0.50:

        print(
            "Moderate cross-dataset generalization."
        )

    elif mean_r2 >= 0:

        print(
            "Weak cross-dataset generalization."
        )

    else:

        print(
            "Poor cross-dataset generalization."
        )

    print()

    print(
        "This is a leave-one-dataset-out "
        "evaluation."
    )

    print(
        "For every experiment, the complete "
        "test dataset is excluded from training."
    )

    print(
        "This provides a stricter test of "
        "generalization than a random train/test split."
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_df.to_csv(
        RESULT_FILE,
        index=False,
    )

    print()

    print(
        f"Results saved to:"
    )

    print(
        RESULT_FILE
    )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print("PHASE 3.3 COMPLETE")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()