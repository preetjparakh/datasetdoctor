import os
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier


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
    PROJECT_ROOT,
)


from phase2.feature_extractor import FEATURE_NAMES


# ============================================================
# PATHS
# ============================================================

TRAINING_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_training_data",
    "finance_training_dataset_expanded.csv",
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "phase2_models",
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "finance_issue_classifier.pkl",
)


# ============================================================
# ISSUE TYPES
# ============================================================

ISSUES = [
    "missing_values",
    "duplicates",
    "outliers",
    "categorical_inconsistency",
    "class_imbalance",
]


# ============================================================
# CONVERT CORRUPTION TYPE → MULTI-LABEL TARGET
# ============================================================

def create_issue_labels(corruption_type):

    text = str(
        corruption_type
    ).lower()

    labels = {
        "missing_values": 0,
        "duplicates": 0,
        "outliers": 0,
        "categorical_inconsistency": 0,
        "class_imbalance": 0,
    }

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    if (
        "missing" in text
    ):

        labels[
            "missing_values"
        ] = 1

    # --------------------------------------------------------
    # Duplicates
    # --------------------------------------------------------

    if (
        "duplicate" in text
    ):

        labels[
            "duplicates"
        ] = 1

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    if (
        "outlier" in text
    ):

        labels[
            "outliers"
        ] = 1

    # --------------------------------------------------------
    # Categorical inconsistency
    # --------------------------------------------------------

    if (
        "categorical_inconsistency"
        in text
    ):

        labels[
            "categorical_inconsistency"
        ] = 1

    # --------------------------------------------------------
    # Class imbalance
    # --------------------------------------------------------

    if (
        "class_imbalance"
        in text
    ):

        labels[
            "class_imbalance"
        ] = 1

    return [
        labels[issue]
        for issue in ISSUES
    ]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(
        TRAINING_FILE
    ):

        raise FileNotFoundError(
            f"Training corpus not found:\n"
            f"{TRAINING_FILE}"
        )

    df = pd.read_csv(
        TRAINING_FILE
    )

    print(
        "Training corpus loaded"
    )

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    return df


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    # --------------------------------------------------------
    # Verify feature columns
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing feature columns:\n"
            + "\n".join(
                missing_features
            )
        )

    if "corruption_type" not in df.columns:

        raise ValueError(
            "corruption_type column "
            "not found."
        )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X = df[
        FEATURE_NAMES
    ].copy()

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    label_rows = []

    for corruption in df[
        "corruption_type"
    ]:

        label_rows.append(
            create_issue_labels(
                corruption
            )
        )

    y = np.array(
        label_rows,
        dtype=int,
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not np.isfinite(
        X.to_numpy()
    ).all():

        raise ValueError(
            "Features contain "
            "NaN or infinity."
        )

    if y.shape[1] != len(
        ISSUES
    ):

        raise ValueError(
            "Unexpected label shape."
        )

    return X, y


# ============================================================
# PRINT LABEL DISTRIBUTION
# ============================================================

def print_label_distribution(y):

    print()
    print("=" * 70)
    print("LABEL DISTRIBUTION")
    print("=" * 70)

    for index, issue in enumerate(
        ISSUES
    ):

        positives = int(
            y[:, index].sum()
        )

        negatives = len(y) - positives

        print(
            f"{issue:35s} "
            f"positive={positives:4d} "
            f"negative={negatives:4d}"
        )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    X_train,
    y_train,
):

    base_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        max_depth=None,
    )

    model = MultiOutputClassifier(
        base_model
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
):

    predictions = model.predict(
        X_test
    )

    print()
    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Hamming loss
    # --------------------------------------------------------

    hamming = hamming_loss(
        y_test,
        predictions,
    )

    print(
        f"Hamming Loss: "
        f"{hamming:.4f}"
    )

    # --------------------------------------------------------
    # Macro F1
    # --------------------------------------------------------

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    print(
        f"Macro F1: "
        f"{macro_f1:.4f}"
    )

    # --------------------------------------------------------
    # Per issue
    # --------------------------------------------------------

    print()

    for index, issue in enumerate(
        ISSUES
    ):

        score = f1_score(
            y_test[:, index],
            predictions[:, index],
            zero_division=0,
        )

        print(
            f"{issue:35s} "
            f"F1 = {score:.4f}"
        )

    # --------------------------------------------------------
    # Detailed reports
    # --------------------------------------------------------

    print()

    for index, issue in enumerate(
        ISSUES
    ):

        print()
        print("-" * 70)

        print(
            f"{issue.upper()}"
        )

        print("-" * 70)

        print(
            classification_report(
                y_test[:, index],
                predictions[:, index],
                target_names=[
                    "No",
                    "Yes",
                ],
                zero_division=0,
            )
        )

    return predictions


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def print_feature_importance(
    model,
):

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    # MultiOutputClassifier contains
    # one RandomForest per issue.

    for index, issue in enumerate(
        ISSUES
    ):

        estimator = model.estimators_[
            index
        ]

        importances = estimator.feature_importances_

        importance_df = pd.DataFrame(
            {
                "feature": FEATURE_NAMES,
                "importance": importances,
            }
        )

        importance_df = (
            importance_df
            .sort_values(
                "importance",
                ascending=False,
            )
            .head(8)
        )

        print()
        print(
            f"TOP FEATURES FOR: "
            f"{issue}"
        )

        print(
            importance_df.to_string(
                index=False
            )
        )


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(
    model,
):

    os.makedirs(
        MODEL_DIR,
        exist_ok=True,
    )

    package = {
        "model": model,
        "model_type": "MultiOutput Random Forest Classifier",
        "feature_names": FEATURE_NAMES,
        "issue_names": ISSUES,
    }

    joblib.dump(
        package,
        MODEL_FILE,
    )

    print()
    print("=" * 70)
    print("MODEL SAVED")
    print("=" * 70)

    print(
        MODEL_FILE
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 3.4")
    print("Finance Data Quality Issue Classifier")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # Prepare
    # --------------------------------------------------------

    X, y = prepare_data(
        df
    )

    print()
    print(
        f"X shape: {X.shape}"
    )

    print(
        f"Y shape: {y.shape}"
    )

    print(
        f"Number of features: "
        f"{len(FEATURE_NAMES)}"
    )

    print(
        f"Number of issue labels: "
        f"{len(ISSUES)}"
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    print_label_distribution(
        y
    )

    # --------------------------------------------------------
    # Train / test split
    #
    # This is the first baseline experiment.
    #
    # We will later perform dataset-level validation
    # just like Phase 3.3.
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    print()
    print("=" * 70)
    print("TRAIN / TEST SPLIT")
    print("=" * 70)

    print(
        f"Training examples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing examples: "
        f"{len(X_test)}"
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print()
    print(
        "Training Multi-Output Random Forest..."
    )

    model = train_model(
        X_train,
        y_train,
    )

    print(
        "✓ Training completed"
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    evaluate_model(
        model,
        X_test,
        y_test,
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    print_feature_importance(
        model
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_model(
        model
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHASE 3.4 COMPLETE")
    print("=" * 70)

    print(
        "✓ Multi-label targets generated"
    )

    print(
        "✓ Random Forest classifier trained"
    )

    print(
        "✓ Model evaluated"
    )

    print(
        "✓ Feature importance calculated"
    )

    print(
        "✓ Model saved successfully"
    )


if __name__ == "__main__":
    main()