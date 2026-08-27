import os
import sys

import joblib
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

sys.path.insert(0, PROJECT_ROOT)


from phase2.feature_extractor import (
    FEATURE_NAMES,
    extract_finance_features,
)


# ============================================================
# PATHS
# ============================================================

MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_models",
    "finance_quality_model.pkl",
)

DATASET_FILE = (
    r"C:\Users\I Am Winner\Desktop\preet\projects\Online Retail.csv"
)


# ============================================================
# LOAD CSV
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
        f"Could not read dataset: {path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 3.2")
    print("Unseen Dataset Test")
    print("=" * 70)

    # ========================================================
    # LOAD MODEL
    # ========================================================

    if not os.path.exists(MODEL_FILE):

        raise FileNotFoundError(
            f"Model not found:\n{MODEL_FILE}"
        )

    package = joblib.load(
        MODEL_FILE
    )

    model = package["model"]

    saved_features = package[
        "feature_names"
    ]

    # ========================================================
    # VERIFY FEATURE SCHEMA
    # ========================================================

    if saved_features != FEATURE_NAMES:

        raise ValueError(
            "Feature schema mismatch "
            "between trained model and "
            "current feature extractor."
        )

    print()
    print("✓ Model loaded")

    print(
        f"Model type: "
        f"{package['model_type']}"
    )

    print(
        f"Feature count: "
        f"{len(FEATURE_NAMES)}"
    )

    # ========================================================
    # LOAD UNSEEN DATASET
    # ========================================================

    print()
    print("Loading unseen dataset...")

    if not os.path.exists(DATASET_FILE):

        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_FILE}"
        )

    df = load_csv(
        DATASET_FILE
    )

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    # ========================================================
    # EXTRACT FEATURES
    # ========================================================
    #
    # Online Retail is deliberately being treated as:
    #
    # Task:
    # EDA / Exploratory
    #
    # Target:
    # None
    #
    # It was NOT used during model training.
    #
    # ========================================================

    features = extract_finance_features(
        df,
        task="EDA / Exploratory",
        target=None,
    )

    # ========================================================
    # CREATE MODEL INPUT
    # ========================================================
    #
    # IMPORTANT:
    #
    # We keep X as a pandas DataFrame rather than converting
    # it to NumPy.
    #
    # This preserves the feature names used during training
    # and avoids the sklearn warning:
    #
    # "X does not have valid feature names"
    #
    # ========================================================

    X = pd.DataFrame(
        [
            [
                features[name]
                for name in FEATURE_NAMES
            ]
        ],
        columns=FEATURE_NAMES,
    )

    # ========================================================
    # VALIDATE FEATURES
    # ========================================================

    if X.shape != (1, len(FEATURE_NAMES)):

        raise ValueError(
            f"Unexpected feature shape: "
            f"{X.shape}"
        )

    if not np.isfinite(
        X.to_numpy()
    ).all():

        raise ValueError(
            "Extracted features contain "
            "NaN or infinity."
        )

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    prediction = model.predict(
        X
    )[0]

    prediction = float(
        np.clip(
            prediction,
            0.0,
            100.0,
        )
    )

    # ========================================================
    # PRINT FEATURES
    # ========================================================

    print()
    print("=" * 70)
    print("EXTRACTED FEATURES")
    print("=" * 70)

    first_row = X.iloc[0]

    for name in FEATURE_NAMES:

        value = first_row[name]

        print(
            f"{name:38s} "
            f"{value:.6f}"
        )

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    print()
    print("=" * 70)
    print("MODEL PREDICTION")
    print("=" * 70)

    print(
        f"Predicted dataset quality: "
        f"{prediction:.2f} / 100"
    )

    # ========================================================
    # INTERPRETATION
    # ========================================================

    if prediction >= 80:

        interpretation = (
            "Relatively high predicted quality"
        )

    elif prediction >= 60:

        interpretation = (
            "Moderate predicted quality"
        )

    else:

        interpretation = (
            "Low predicted quality"
        )

    print(
        f"Interpretation: "
        f"{interpretation}"
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("UNSEEN DATASET TEST COMPLETE")
    print("=" * 70)

    print(
        "✓ Dataset was not used during training"
    )

    print(
        "✓ Same 32-feature representation used"
    )

    print(
        "✓ Feature names preserved"
    )

    print(
        "✓ No NaN values"
    )

    print(
        "✓ No infinite values"
    )

    print(
        "✓ Model generated a prediction"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()