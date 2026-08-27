import os
import sys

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


# ============================================================
# FEATURE EXTRACTOR
# ============================================================

from phase2.feature_extractor import (
    FEATURE_NAMES,
    extract_finance_features,
    features_to_vector,
)


# ============================================================
# DATASET PATHS
# ============================================================

DATASETS_DIR = os.path.join(
    PROJECT_ROOT,
    "datasets",
)

ORIGINAL_PATH = os.path.join(
    DATASETS_DIR,
    "original.csv",
)

LOAN_PATH = os.path.join(
    DATASETS_DIR,
    "loan.csv",
)

GERMAN_CREDIT_PATH = os.path.join(
    DATASETS_DIR,
    "german_credit_data.csv",
)


# Online Retail is optional for the finance
# feature extractor sanity check.
ONLINE_RETAIL_PATH = os.path.join(
    DATASETS_DIR,
    "Online Retail.csv",
)


# ============================================================
# CSV LOADER
# ============================================================

def load_csv(path):
    """
    Load CSV while trying common encodings.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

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
                f"Loaded "
                f"{os.path.basename(path)} "
                f"using {encoding}"
            )

            return df

        except UnicodeDecodeError:

            continue

    raise ValueError(
        f"Could not read {path} "
        f"using supported encodings."
    )


# ============================================================
# FEATURE INSPECTION
# ============================================================

def inspect(
    path,
    task,
    target=None,
):
    """
    Load a dataset, extract features and validate
    the fixed feature representation.
    """

    print("\n" + "=" * 65)

    print(
        f"{os.path.basename(path)} "
        f"| Task={task} "
        f"| Target={target}"
    )

    print("=" * 65)

    df = load_csv(path)

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    # --------------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------------

    features = extract_finance_features(
        df,
        task=task,
        target=target,
    )

    names, vector = features_to_vector(
        features
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert names == FEATURE_NAMES

    assert len(vector) == len(
        FEATURE_NAMES
    )

    assert np.isfinite(vector).all()

    assert not np.isnan(vector).any()

    # --------------------------------------------------------
    # PRINT FEATURES
    # --------------------------------------------------------

    print(
        "\nExtracted features:"
    )

    for name, value in zip(
        names,
        vector,
    ):

        print(
            f"{name:38s} "
            f"{value:.6f}"
        )

    print(
        f"\nFeature count: "
        f"{len(vector)}"
    )

    print(
        "✓ Fixed feature schema"
    )

    print(
        "✓ No NaN"
    )

    print(
        "✓ No infinity"
    )

    return vector


# ============================================================
# MAIN TEST
# ============================================================

def main():

    # ========================================================
    # 1. ORIGINAL CREDIT DATASET
    #    Classification
    # ========================================================

    original_classification = inspect(
        ORIGINAL_PATH,
        task="Classification",
        target="default",
    )


    # ========================================================
    # 2. ORIGINAL CREDIT DATASET
    #    Regression
    # ========================================================

    original_regression = inspect(
        ORIGINAL_PATH,
        task="Regression",
        target="loan",
    )


    # ========================================================
    # 3. LOAN DATASET
    #    Classification
    # ========================================================

    loan_classification = inspect(
        LOAN_PATH,
        task="Classification",
        target="Loan_Status",
    )


    # ========================================================
    # 4. GERMAN CREDIT DATASET
    #    Classification
    # ========================================================

    german_credit_classification = inspect(
        GERMAN_CREDIT_PATH,
        task="Classification",
        target="Risk",
    )


    # ========================================================
    # BASIC VALIDATION
    # ========================================================

    vectors = [
        original_classification,
        original_regression,
        loan_classification,
        german_credit_classification,
    ]

    # Every dataset must produce exactly 32 features.

    for vector in vectors:

        assert len(vector) == len(
            FEATURE_NAMES
        )

        assert np.isfinite(
            vector
        ).all()

        assert not np.isnan(
            vector
        ).any()


    # Classification and regression should
    # produce different representations.

    assert not np.array_equal(
        original_classification,
        original_regression,
    )


    # ========================================================
    # FINAL RESULT
    # ========================================================

    print(
        "\n" + "=" * 65
    )

    print(
        "PHASE 2 FINANCE FEATURE EXTRACTOR TEST PASSED"
    )

    print(
        "=" * 65
    )

    print(
        f"Fixed feature count: "
        f"{len(FEATURE_NAMES)}"
    )

    print(
        "✓ Original credit classification works."
    )

    print(
        "✓ Original credit regression works."
    )

    print(
        "✓ Loan classification works."
    )

    print(
        "✓ German credit classification works."
    )

    print(
        "✓ Classification and regression "
        "representations differ."
    )

    print(
        "✓ No NaN values."
    )

    print(
        "✓ No infinite values."
    )

    print(
        "✓ Finance feature extractor is ready "
        "for training data generation."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()