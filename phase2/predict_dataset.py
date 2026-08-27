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

sys.path.insert(
    0,
    PROJECT_ROOT
)


from phase2.feature_extractor import (
    FEATURE_NAMES,
    extract_finance_features,
)


# ============================================================
# MODEL PATHS
# ============================================================

QUALITY_MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_models",
    "finance_quality_model.pkl"
)

ISSUE_MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "phase2_models",
    "finance_issue_classifier.pkl"
)


# ============================================================
# ISSUE LABELS
# ============================================================

ISSUE_NAMES = [
    "missing_values",
    "duplicates",
    "outliers",
    "categorical_inconsistency",
    "class_imbalance",
]


# ============================================================
# CSV LOADER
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
                f"Loaded dataset using {encoding}"
            )

            return df

        except UnicodeDecodeError:

            continue

    raise ValueError(
        "Could not read the CSV file using "
        "the supported encodings."
    )


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    if not os.path.exists(
        QUALITY_MODEL_FILE
    ):

        raise FileNotFoundError(
            "Quality model not found:\n"
            f"{QUALITY_MODEL_FILE}"
        )

    if not os.path.exists(
        ISSUE_MODEL_FILE
    ):

        raise FileNotFoundError(
            "Issue classifier not found:\n"
            f"{ISSUE_MODEL_FILE}"
        )

    quality_package = joblib.load(
        QUALITY_MODEL_FILE
    )

    issue_package = joblib.load(
        ISSUE_MODEL_FILE
    )

    quality_model = quality_package[
        "model"
    ]

    issue_model = issue_package[
        "model"
    ]

    quality_features = quality_package[
        "feature_names"
    ]

    issue_features = issue_package[
        "feature_names"
    ]

    # --------------------------------------------------------
    # Verify feature schemas
    # --------------------------------------------------------

    if quality_features != FEATURE_NAMES:

        raise ValueError(
            "Quality model feature schema "
            "does not match feature extractor."
        )

    if issue_features != FEATURE_NAMES:

        raise ValueError(
            "Issue classifier feature schema "
            "does not match feature extractor."
        )

    return (
        quality_model,
        issue_model,
        quality_package,
        issue_package,
    )


# ============================================================
# TARGET / TASK DETECTION
# ============================================================

def determine_task(
    df,
    target
):

    if target is None:

        return "EDA / Exploratory"

    if target not in df.columns:

        raise ValueError(
            f"Target column '{target}' "
            f"does not exist in the dataset."
        )

    series = df[target].dropna()

    if len(series) == 0:

        raise ValueError(
            f"Target column '{target}' "
            "contains no usable values."
        )

    # --------------------------------------------------------
    # Object / categorical target
    # --------------------------------------------------------

    if (
    pd.api.types.is_object_dtype(series)
    or isinstance(
        series.dtype,
        pd.CategoricalDtype
    )
    or pd.api.types.is_bool_dtype(series)
):
     return "Classification"

    # --------------------------------------------------------
    # Numeric target
    #
    # A small number of unique values usually indicates
    # classification.
    # --------------------------------------------------------

    unique_count = series.nunique()

    if unique_count <= 10:

        return "Classification"

    return "Regression"


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def create_feature_dataframe(
    df,
    task,
    target
):

    features = extract_finance_features(
        df,
        task=task,
        target=target
    )

    values = [
        features[name]
        for name in FEATURE_NAMES
    ]

    X = pd.DataFrame(
        [values],
        columns=FEATURE_NAMES
    )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if len(X.columns) != len(
        FEATURE_NAMES
    ):

        raise ValueError(
            "Incorrect number of features."
        )

    if list(X.columns) != FEATURE_NAMES:

        raise ValueError(
            "Feature names do not match "
            "the trained model schema."
        )

    if not np.isfinite(
        X.to_numpy()
    ).all():

        raise ValueError(
            "Extracted features contain "
            "NaN or infinity."
        )

    return X, features


# ============================================================
# QUALITY INTERPRETATION
# ============================================================

def interpret_quality(score):

    if score >= 80:

        return "High"

    elif score >= 60:

        return "Moderate"

    else:

        return "Low"


# ============================================================
# STATISTICAL EVIDENCE
# ============================================================

def collect_evidence(
    features,
    target,
    task
):

    evidence = {}

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_rate = (
        features["missing_rate"]
    )

    evidence["missing_values"] = {
        "rate": float(missing_rate),
        "detected": bool(
            missing_rate > 0
        ),
        "message": (
            f"{missing_rate * 100:.2f}% "
            "of dataset cells are missing."
        ),
    }

    # --------------------------------------------------------
    # Duplicates
    # --------------------------------------------------------

    duplicate_rate = (
        features["duplicate_rate"]
    )

    evidence["duplicates"] = {
        "rate": float(duplicate_rate),
        "detected": bool(
            duplicate_rate > 0
        ),
        "message": (
            f"{duplicate_rate * 100:.2f}% "
            "of rows are duplicates."
        ),
    }

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    outlier_rate = (
        features["outlier_rate"]
    )

    evidence["outliers"] = {
        "rate": float(outlier_rate),
        "detected": bool(
            outlier_rate > 0
        ),
        "message": (
            f"{outlier_rate * 100:.2f}% "
            "estimated outlier rate."
        ),
    }

    # --------------------------------------------------------
    # Categorical inconsistency
    # --------------------------------------------------------

    categorical_rate = (
        features[
            "categorical_inconsistency_ratio"
        ]
    )

    evidence["categorical_inconsistency"] = {
        "rate": float(categorical_rate),
        "detected": bool(
            categorical_rate > 0
        ),
        "message": (
            f"{categorical_rate * 100:.2f}% "
            "categorical inconsistency ratio."
        ),
    }

    # --------------------------------------------------------
    # Class imbalance
    # --------------------------------------------------------

    if target is not None and task == "Classification":

        imbalance_ratio = (
            features[
                "class_imbalance_ratio"
            ]
        )

        class_count = (
            features[
                "target_class_count"
            ]
        )

        evidence["class_imbalance"] = {
            "rate": float(
                imbalance_ratio
            ),
            "detected": bool(
                imbalance_ratio > 0
            ),
            "class_count": int(
                class_count
            ),
            "message": (
                f"{int(class_count)} target classes "
                f"detected; imbalance ratio = "
                f"{imbalance_ratio:.4f}."
            ),
        }

    else:

        evidence["class_imbalance"] = {
            "rate": None,
            "detected": None,
            "class_count": 0,
            "message": (
                "Class imbalance was not evaluated "
                "because no classification target "
                "was selected."
            ),
        }

    return evidence


# ============================================================
# ISSUE RECOMMENDATIONS
# ============================================================

def generate_recommendations(
    issues,
    evidence,
    target,
    task
):

    recommendations = []

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    if evidence[
        "missing_values"
    ]["detected"]:

        rate = (
            evidence[
                "missing_values"
            ]["rate"] * 100
        )

        recommendations.append(
            f"Investigate missing values. "
            f"Approximately {rate:.2f}% "
            "of dataset cells are missing."
        )

    # --------------------------------------------------------
    # Duplicates
    # --------------------------------------------------------

    if evidence[
        "duplicates"
    ]["detected"]:

        rate = (
            evidence[
                "duplicates"
            ]["rate"] * 100
        )

        recommendations.append(
            f"Review duplicate records. "
            f"Approximately {rate:.2f}% "
            "of rows are duplicates."
        )

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    if evidence[
        "outliers"
    ]["detected"]:

        rate = (
            evidence[
                "outliers"
            ]["rate"] * 100
        )

        recommendations.append(
            f"Inspect extreme numerical values. "
            f"The estimated outlier rate is "
            f"{rate:.2f}%."
        )

    # --------------------------------------------------------
    # Categorical inconsistency
    # --------------------------------------------------------

    if evidence[
        "categorical_inconsistency"
    ]["detected"]:

        recommendations.append(
            "Normalize categorical values such as "
            "differences in capitalization, spacing, "
            "or category representation."
        )

    # --------------------------------------------------------
    # Class imbalance
    # --------------------------------------------------------

    class_evidence = evidence[
        "class_imbalance"
    ]

    if class_evidence["detected"] is True:

        recommendations.append(
            "Check target-class distribution. "
            "Consider stratified splitting, "
            "class weights, or resampling before "
            "training a predictive model."
        )

    elif target is None:

        recommendations.append(
            "Select a target column if you want "
            "Dataset Doctor to evaluate class imbalance."
        )

    # --------------------------------------------------------
    # Model-based warning
    # --------------------------------------------------------

    model_detected = [
        name
        for name, detected
        in issues.items()
        if detected
    ]

    if model_detected:

        recommendations.append(
            "The ML issue classifier also identified: "
            +
            ", ".join(
                name.replace(
                    "_",
                    " "
                )
                for name in model_detected
            )
            + "."
        )

    # --------------------------------------------------------
    # No evidence
    # --------------------------------------------------------

    if not recommendations:

        recommendations.append(
            "No major data-quality issues were "
            "identified from the available statistical "
            "evidence."
        )

    return recommendations


# ============================================================
# MAIN ANALYSIS FUNCTION
# ============================================================

def analyze_dataset(
    dataset_path,
    target=None
):

    print()
    print("=" * 70)
    print("DATASET DOCTOR - DATASET ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    print()
    print("Loading models...")

    (
        quality_model,
        issue_model,
        quality_package,
        issue_package,
    ) = load_models()

    print(
        "✓ Quality model loaded"
    )

    print(
        "✓ Issue classifier loaded"
    )

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print()
    print("Loading dataset...")

    df = load_csv(
        dataset_path
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    # --------------------------------------------------------
    # Determine task
    # --------------------------------------------------------

    task = determine_task(
        df,
        target
    )

    print()
    print(
        f"Task: {task}"
    )

    if target is not None:

        print(
            f"Target: {target}"
        )

    else:

        print(
            "Target: None "
            "(EDA mode)"
        )

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    print()
    print(
        "Extracting dataset features..."
    )

    X, features = create_feature_dataframe(
        df,
        task,
        target
    )

    print(
        f"✓ Extracted {len(FEATURE_NAMES)} features"
    )

    # --------------------------------------------------------
    # Quality prediction
    # --------------------------------------------------------

    quality_prediction = (
        quality_model.predict(X)[0]
    )

    quality_score = float(
        np.clip(
            quality_prediction,
            0.0,
            100.0
        )
    )

    quality_level = interpret_quality(
        quality_score
    )

    # --------------------------------------------------------
    # ML issue prediction
    # --------------------------------------------------------

    issue_prediction = (
        issue_model.predict(X)
    )

    issue_prediction = np.asarray(
        issue_prediction
    )

    if issue_prediction.ndim == 2:

        issue_values = (
            issue_prediction[0]
        )

    else:

        issue_values = issue_prediction

    ml_issues = {}

    for name, value in zip(
        ISSUE_NAMES,
        issue_values
    ):

        ml_issues[name] = bool(
            int(value) == 1
        )

    # --------------------------------------------------------
    # Do not allow ML classifier to claim that class
    # imbalance exists when no target was supplied.
    # --------------------------------------------------------

    if target is None:

        ml_issues[
            "class_imbalance"
        ] = False

    # --------------------------------------------------------
    # Statistical evidence
    # --------------------------------------------------------

    evidence = collect_evidence(
        features,
        target,
        task
    )

    # --------------------------------------------------------
    # Final issue result
    #
    # For observable data-quality properties, we use actual
    # dataset evidence.
    #
    # The ML classifier remains available separately.
    # --------------------------------------------------------

    issues = {}

    issues[
        "missing_values"
    ] = evidence[
        "missing_values"
    ]["detected"]

    issues[
        "duplicates"
    ] = evidence[
        "duplicates"
    ]["detected"]

    issues[
        "outliers"
    ] = evidence[
        "outliers"
    ]["detected"]

    issues[
        "categorical_inconsistency"
    ] = evidence[
        "categorical_inconsistency"
    ]["detected"]

    if target is not None:

        issues[
            "class_imbalance"
        ] = evidence[
            "class_imbalance"
        ]["detected"]

    else:

        issues[
            "class_imbalance"
        ] = False

    # --------------------------------------------------------
    # Recommendations
    # --------------------------------------------------------

    recommendations = (
        generate_recommendations(
            ml_issues,
            evidence,
            target,
            task
        )
    )

    # --------------------------------------------------------
    # Dataset metrics
    # --------------------------------------------------------

    metrics = {

        "rows": int(
            len(df)
        ),

        "columns": int(
            len(df.columns)
        ),

        "missing_rate": float(
            features[
                "missing_rate"
            ]
        ),

        "duplicate_rate": float(
            features[
                "duplicate_rate"
            ]
        ),

        "outlier_rate": float(
            features[
                "outlier_rate"
            ]
        ),

        "categorical_inconsistency_rate": float(
            features[
                "categorical_inconsistency_ratio"
            ]
        ),

        "class_imbalance_ratio": (
            None
            if target is None
            else float(
                features[
                    "class_imbalance_ratio"
                ]
            )
        ),
    }

    # --------------------------------------------------------
    # Result object
    # --------------------------------------------------------

    result = {

        "dataset_name": os.path.basename(
            dataset_path
        ),

        "dataset_path": dataset_path,

        "task": task,

        "target": target,

        "quality_score": quality_score,

        "quality_level": quality_level,

        "issues": issues,

        "ml_issues": ml_issues,

        "evidence": evidence,

        "metrics": metrics,

        "features": features,

        "recommendations": recommendations,
    }

    return result


# ============================================================
# PRINT RESULT
# ============================================================

def print_result(
    result
):

    print()
    print("=" * 70)
    print("DATASET QUALITY RESULT")
    print("=" * 70)

    print()

    print(
        f"Dataset: "
        f"{result['dataset_name']}"
    )

    print(
        f"Task: "
        f"{result['task']}"
    )

    if result["target"] is not None:

        print(
            f"Target: "
            f"{result['target']}"
        )

    else:

        print(
            "Target: None "
            "(EDA mode)"
        )

    print()

    print(
        f"Quality Score: "
        f"{result['quality_score']:.2f} / 100"
    )

    print(
        f"Quality Level: "
        f"{result['quality_level']}"
    )

    # --------------------------------------------------------
    # Issues
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("DETECTED ISSUES")
    print("-" * 70)

    for name, detected in result[
        "issues"
    ].items():

        display_name = (
            name.replace(
                "_",
                " "
            ).title()
        )

        if (
            name == "class_imbalance"
            and result["target"] is None
        ):

            print(
                f"○ {display_name}: "
                f"Not evaluated"
            )

        elif detected:

            print(
                f"⚠ {display_name}"
            )

        else:

            print(
                f"✓ {display_name}"
            )

    # --------------------------------------------------------
    # Statistical evidence
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("DATASET EVIDENCE")
    print("-" * 70)

    evidence = result[
        "evidence"
    ]

    print(
        "Missing Values:              "
        f"{evidence['missing_values']['message']}"
    )

    print(
        "Duplicates:                  "
        f"{evidence['duplicates']['message']}"
    )

    print(
        "Outliers:                    "
        f"{evidence['outliers']['message']}"
    )

    print(
        "Categorical Inconsistency:   "
        f"{evidence['categorical_inconsistency']['message']}"
    )

    print(
        "Class Imbalance:             "
        f"{evidence['class_imbalance']['message']}"
    )

    # --------------------------------------------------------
    # ML predictions
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("ML ISSUE CLASSIFIER")
    print("-" * 70)

    for name, detected in result[
        "ml_issues"
    ].items():

        display_name = (
            name.replace(
                "_",
                " "
            ).title()
        )

        if detected:

            print(
                f"⚠ {display_name}"
            )

        else:

            print(
                f"✓ {display_name}"
            )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("DATASET METRICS")
    print("-" * 70)

    metrics = result[
        "metrics"
    ]

    print(
        f"Rows:                         "
        f"{metrics['rows']:,}"
    )

    print(
        f"Columns:                      "
        f"{metrics['columns']:,}"
    )

    print(
        f"Missing Rate:                 "
        f"{metrics['missing_rate'] * 100:.2f}%"
    )

    print(
        f"Duplicate Rate:               "
        f"{metrics['duplicate_rate'] * 100:.2f}%"
    )

    print(
        f"Outlier Rate:                 "
        f"{metrics['outlier_rate'] * 100:.2f}%"
    )

    print(
        f"Categorical Inconsistency:    "
        f"{metrics['categorical_inconsistency_rate'] * 100:.2f}%"
    )

    if (
        metrics["class_imbalance_ratio"]
        is not None
    ):

        print(
            f"Class Imbalance Ratio:        "
            f"{metrics['class_imbalance_ratio']:.4f}"
        )

    else:

        print(
            "Class Imbalance Ratio:        "
            "Not evaluated"
        )

    # --------------------------------------------------------
    # Recommendations
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("RECOMMENDATIONS")
    print("-" * 70)

    for index, recommendation in enumerate(
        result["recommendations"],
        start=1
    ):

        print(
            f"{index}. "
            f"{recommendation}"
        )

    print()
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


# ============================================================
# TARGET SELECTION
# ============================================================

def select_target(
    df
):

    print()
    print("=" * 70)
    print("TARGET COLUMN SELECTION")
    print("=" * 70)

    print()
    print(
        "Available columns:"
    )

    for index, column in enumerate(
        df.columns,
        start=1
    ):

        dtype = str(
            df[column].dtype
        )

        unique_count = (
            df[column].nunique(
                dropna=True
            )
        )

        print(
            f"{index:2d}. "
            f"{column:<30} "
            f"type={dtype:<12} "
            f"unique={unique_count}"
        )

    print()
    print(
        "Enter the target column name."
    )

    print(
        "Press ENTER if this dataset "
        "has no target and should be "
        "analyzed in EDA mode."
    )

    target = input(
        "\nTarget column: "
    ).strip()

    if target == "":

        return None

    if target not in df.columns:

        raise ValueError(
            f"Target column '{target}' "
            "does not exist."
        )

    return target


# ============================================================
# COMMAND LINE ENTRY
# ============================================================

def main():

    print("=" * 70)
    print("DATASET DOCTOR - PHASE 4")
    print("Inference Pipeline")
    print("=" * 70)

    # --------------------------------------------------------
    # Dataset to test
    # --------------------------------------------------------

    dataset_path = os.path.join(
        PROJECT_ROOT,
        "datasets",
        "german_credit_data.csv"
    )

    if not os.path.exists(
        dataset_path
    ):

        raise FileNotFoundError(
            "Dataset not found:\n"
            f"{dataset_path}"
        )

    # --------------------------------------------------------
    # Load dataset once for target selection
    # --------------------------------------------------------

    print()
    print("Loading dataset for analysis...")

    df = load_csv(
        dataset_path
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    # --------------------------------------------------------
    # Select target
    # --------------------------------------------------------

    target = select_target(
        df
    )

    # --------------------------------------------------------
    # Run analysis
    # --------------------------------------------------------

    result = analyze_dataset(
        dataset_path,
        target=target
    )

    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print_result(
        result
    )


if __name__ == "__main__":

    main()