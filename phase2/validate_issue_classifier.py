import os
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier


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

MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_models",
    "finance_issue_classifier.pkl",
)


# ============================================================
# ISSUES
# ============================================================

ISSUES = [
    "missing_values",
    "duplicates",
    "outliers",
    "categorical_inconsistency",
    "class_imbalance",
]


# ============================================================
# LABEL GENERATION
# ============================================================

def create_issue_labels(
    corruption_type
):

    text = str(
        corruption_type
    ).lower()

    labels = {
        issue: 0
        for issue in ISSUES
    }

    if "missing" in text:
        labels["missing_values"] = 1

    if "duplicate" in text:
        labels["duplicates"] = 1

    if "outlier" in text:
        labels["outliers"] = 1

    if (
        "categorical_inconsistency"
        in text
    ):
        labels[
            "categorical_inconsistency"
        ] = 1

    if "class_imbalance" in text:
        labels[
            "class_imbalance"
        ] = 1

    return [
        labels[issue]
        for issue in ISSUES
    ]


# ============================================================
# LOAD CORPUS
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

    return df


# ============================================================
# PREPARE
# ============================================================

def prepare_data(
    df
):

    X = df[
        FEATURE_NAMES
    ].copy()

    y = np.array(
        [
            create_issue_labels(
                corruption
            )
            for corruption
            in df["corruption_type"]
        ],
        dtype=int,
    )

    datasets = (
        df["source_dataset"]
        .astype(str)
        .values
    )

    return (
        X,
        y,
        datasets,
    )


# ============================================================
# TRAIN
# ============================================================

def train_model(
    X,
    y
):

    base = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    model = MultiOutputClassifier(
        base
    )

    model.fit(
        X,
        y
    )

    return model


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    model,
    X_test,
    y_test,
    dataset_name
):

    predictions = model.predict(
        X_test
    )

    print()
    print("=" * 70)
    print(
        f"TEST DATASET: "
        f"{dataset_name}"
    )
    print("=" * 70)

    for i, issue in enumerate(
        ISSUES
    ):

        precision = precision_score(
            y_test[:, i],
            predictions[:, i],
            zero_division=0,
        )

        recall = recall_score(
            y_test[:, i],
            predictions[:, i],
            zero_division=0,
        )

        f1 = f1_score(
            y_test[:, i],
            predictions[:, i],
            zero_division=0,
        )

        print(
            f"{issue:35s}"
        )

        print(
            f"  Precision: {precision:.4f}"
        )

        print(
            f"  Recall   : {recall:.4f}"
        )

        print(
            f"  F1       : {f1:.4f}"
        )

    hamming = hamming_loss(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    print()
    print(
        f"Hamming Loss: {hamming:.4f}"
    )

    print(
        f"Macro F1    : {macro_f1:.4f}"
    )

    return macro_f1


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 3.5")
    print("Dataset-Level Issue Classifier Validation")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_data()

    print()
    print(
        f"Corpus rows: {len(df)}"
    )

    print()
    print("Dataset distribution:")

    print(
        df[
            "source_dataset"
        ].value_counts()
    )

    # --------------------------------------------------------
    # Prepare
    # --------------------------------------------------------

    X, y, datasets = prepare_data(
        df
    )

    # --------------------------------------------------------
    # Three leave-one-dataset-out tests
    # --------------------------------------------------------

    unique_datasets = [
        "original",
        "loan",
        "german_credit",
    ]

    results = []

    for test_dataset in unique_datasets:

        train_mask = (
            datasets
            != test_dataset
        )

        test_mask = (
            datasets
            == test_dataset
        )

        X_train = X.loc[
            train_mask
        ]

        y_train = y[
            train_mask
        ]

        X_test = X.loc[
            test_mask
        ]

        y_test = y[
            test_mask
        ]

        print()
        print("=" * 70)
        print(
            f"TRAINING DATASETS: "
            f"{', '.join(
                d for d in unique_datasets
                if d != test_dataset
            )}"
        )

        print(
            f"TEST DATASET: "
            f"{test_dataset}"
        )

        print("=" * 70)

        print(
            f"Training examples: "
            f"{len(X_train)}"
        )

        print(
            f"Testing examples: "
            f"{len(X_test)}"
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model = train_model(
            X_train,
            y_train
        )

        # ----------------------------------------------------
        # Evaluate
        # ----------------------------------------------------

        macro_f1 = evaluate(
            model,
            X_test,
            y_test,
            test_dataset,
        )

        results.append(
            {
                "test_dataset":
                    test_dataset,
                "macro_f1":
                    macro_f1,
            }
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 70)
    print("GENERALIZATION SUMMARY")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    mean_f1 = (
        results_df[
            "macro_f1"
        ].mean()
    )

    print()
    print(
        f"Mean Macro F1: "
        f"{mean_f1:.4f}"
    )

    print()
    print("=" * 70)

    if mean_f1 >= 0.85:

        print(
            "STRONG CROSS-DATASET "
            "GENERALIZATION"
        )

    elif mean_f1 >= 0.70:

        print(
            "MODERATE CROSS-DATASET "
            "GENERALIZATION"
        )

    else:

        print(
            "WEAK CROSS-DATASET "
            "GENERALIZATION"
        )

    print("=" * 70)

    print()
    print(
        "Important:"
    )

    print(
        "The test dataset is completely "
        "excluded from training."
    )

    print()
    print(
        "PHASE 3.5 COMPLETE"
    )


if __name__ == "__main__":
    main()