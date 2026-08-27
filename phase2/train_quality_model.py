import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = os.path.join(
    "phase2_training_data",
    "finance_training_dataset_expanded.csv"
)

MODEL_DIR = "phase2_models"

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "finance_quality_model.pkl"
)


# ============================================================
# RANDOM SEED
# ============================================================

RANDOM_STATE = 42


# ============================================================
# THE 32 FEATURES USED BY THE MODEL
# ============================================================

FEATURE_NAMES = [
    "row_count",
    "column_count",
    "log_row_count",
    "numeric_ratio",
    "categorical_ratio",
    "feature_to_row_ratio",
    "missing_rate",
    "duplicate_rate",
    "constant_column_ratio",
    "outlier_rate",
    "numeric_text_ratio",
    "categorical_inconsistency_ratio",
    "mean_numeric_skew_abs",
    "mean_numeric_unique_ratio",
    "mean_categorical_cardinality",
    "mean_categorical_unique_ratio",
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
    "target_missing_rate",
    "target_unique_ratio",
    "target_class_count",
    "class_imbalance_ratio",
    "target_skew",
]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 3.1")
    print("Finance Dataset Quality Model")
    print("=" * 70)

    # --------------------------------------------------------
    # Load training data
    # --------------------------------------------------------

    if not os.path.exists(INPUT_FILE):

        raise FileNotFoundError(
            f"Training dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print()
    print("Training dataset loaded")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    # --------------------------------------------------------
    # Check features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing model features:\n"
            + "\n".join(missing_features)
        )

    # --------------------------------------------------------
    # X = input features
    # --------------------------------------------------------

    X = df[
        FEATURE_NAMES
    ].copy()

    # --------------------------------------------------------
    # y = target we want to predict
    # --------------------------------------------------------

    y = df[
        "quality_score"
    ].copy()

    print()
    print(
        f"X shape: {X.shape}"
    )

    print(
        f"y shape: {y.shape}"
    )

    print(
        f"Number of features: {X.shape[1]}"
    )

    # --------------------------------------------------------
    # Validate data
    # --------------------------------------------------------

    if X.isna().any().any():

        raise ValueError(
            "X contains missing values."
        )

    if y.isna().any():

        raise ValueError(
            "y contains missing values."
        )

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "X contains infinite values."
        )

    if not np.isfinite(
        y.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "y contains infinite values."
        )

    # --------------------------------------------------------
    # Train / test split
    # --------------------------------------------------------
    #
    # 80% -> training
    # 20% -> testing
    #
    # random_state makes the split reproducible.
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
        )
    )

    print()
    print("Train / Test split")
    print(
        f"Training examples: {len(X_train)}"
    )
    print(
        f"Testing examples: {len(X_test)}"
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print()
    print("Training Random Forest...")

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    print("✓ Training completed")

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print()
    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)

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
    # Example predictions
    # --------------------------------------------------------

    results = pd.DataFrame({
        "actual": y_test.values,
        "predicted": predictions,
    })

    results["error"] = (
        results["predicted"]
        -
        results["actual"]
    )

    print()
    print("Sample predictions:")

    print(
        results.head(10).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    print()
    print("=" * 70)
    print("TOP FEATURES")
    print("=" * 70)

    print(
        importance.head(10).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    package = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "model_type": "RandomForestRegressor",
    }

    joblib.dump(
        package,
        MODEL_FILE
    )

    print()
    print("=" * 70)
    print("MODEL SAVED")
    print("=" * 70)

    print(
        MODEL_FILE
    )

    print()
    print("✓ Model trained")
    print("✓ Model evaluated")
    print("✓ Feature importance calculated")
    print("✓ Model saved successfully")


if __name__ == "__main__":
    main()