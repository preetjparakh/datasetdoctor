import re
from typing import Dict, Iterable

import numpy as np
import pandas as pd


# ============================================================
# FINANCE SEMANTIC GROUPS
# ============================================================

FINANCE_GROUPS = {
    "income": [
        "income",
        "salary",
        "wage",
        "earnings",
        "revenue",
    ],
    "age": [
        "age",
        "dob",
        "birth",
    ],
    "loan": [
        "loan",
        "principal",
        "borrowing",
        "credit_amount",
        "loan_amount",
    ],
    "credit": [
        "credit",
        "credit_score",
        "creditscore",
        "bureau",
    ],
    "debt": [
        "debt",
        "liability",
        "liabilities",
        "outstanding",
        "debt_ratio",
    ],
    "default": [
        "default",
        "delinquent",
        "delinquency",
        "bad_loan",
        "chargeoff",
        "charged_off",
    ],
    "employment": [
        "employment",
        "employer",
        "occupation",
        "job",
        "work",
    ],
    "transaction": [
        "transaction",
        "txn",
        "payment",
        "purchase",
        "merchant",
        "amount",
    ],
    "interest": [
        "interest",
        "rate",
        "apr",
        "interest_rate",
    ],
    "term": [
        "term",
        "tenure",
        "duration",
        "months",
    ],
    "customer": [
        "customer",
        "client",
        "borrower",
        "member",
        "account",
    ],
}


# ============================================================
# FIXED FEATURE SCHEMA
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
# HELPER FUNCTIONS
# ============================================================

def normalize_name(name: str) -> str:
    """
    Normalize a column name so semantic matching becomes
    case-insensitive and tolerant of spaces/hyphens.

    Examples:
        "Credit Score" -> "credit_score"
        "Loan-Amount"  -> "loan_amount"
        "AGE"          -> "age"
    """

    text = str(name).lower()

    text = text.replace("-", "_")
    text = text.replace(" ", "_")

    return re.sub(r"[^a-z0-9_]", "", text)


def matches_group(
    column_names: Iterable[str],
    keywords: Iterable[str],
) -> bool:
    """
    Check whether any column belongs to a finance semantic group.
    """

    normalized_columns = [
        normalize_name(column)
        for column in column_names
    ]

    for column in normalized_columns:
        for keyword in keywords:

            key = normalize_name(keyword)

            if column == key or key in column:
                return True

    return False


def safe_divide(
    a: float,
    b: float,
) -> float:
    """
    Safe division to avoid division-by-zero.
    """

    if b == 0:
        return 0.0

    return float(a / b)


def finite(value: float) -> float:
    """
    Convert NaN / infinity into a safe finite number.
    """

    if not np.isfinite(value):
        return 0.0

    return float(value)


# ============================================================
# MAIN FEATURE EXTRACTION
# ============================================================

def extract_finance_features(
    df: pd.DataFrame,
    task: str = "Classification",
    target: str | None = None,
) -> Dict[str, float]:
    """
    Convert a finance dataset into a fixed-length numerical
    feature representation.

    The output always contains exactly 32 features.

    Parameters
    ----------
    df:
        Input pandas DataFrame.

    task:
        "Classification", "Regression", or another exploratory
        task such as "EDA / Exploratory".

    target:
        Name of the target column, if applicable.
    """

    # --------------------------------------------------------
    # BASIC VALIDATION
    # --------------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    rows = len(df)
    columns = len(df.columns)

    # --------------------------------------------------------
    # COLUMN TYPES
    # --------------------------------------------------------

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=[
            "object",
            "string",
            "category",
        ]
    ).columns.tolist()

    # --------------------------------------------------------
    # BASIC DATASET STRUCTURE
    # --------------------------------------------------------

    numeric_ratio = safe_divide(
        len(numeric_cols),
        columns,
    )

    categorical_ratio = safe_divide(
        len(categorical_cols),
        columns,
    )

    feature_to_row_ratio = safe_divide(
        columns,
        rows,
    )

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    total_cells = rows * columns

    missing_rate = safe_divide(
        float(
            df.isna().sum().sum()
        ),
        total_cells,
    )

    # --------------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------------

    duplicate_rate = safe_divide(
        float(
            df.duplicated().sum()
        ),
        rows,
    )

    # --------------------------------------------------------
    # CONSTANT COLUMNS
    # --------------------------------------------------------

    constant_columns = sum(
        df[column].nunique(
            dropna=False
        ) <= 1
        for column in df.columns
    )

    constant_column_ratio = safe_divide(
        float(constant_columns),
        columns,
    )

    # ========================================================
    # NUMERIC FEATURES
    # ========================================================

    numeric_outlier_rates = []
    numeric_skews = []
    numeric_unique_ratios = []

    for col in numeric_cols:

        series = pd.to_numeric(
            df[col],
            errors="coerce",
        ).dropna()

        # Too few observations for meaningful
        # statistical calculations.
        if len(series) < 5:
            continue

        # ----------------------------------------------------
        # OUTLIERS USING IQR
        # ----------------------------------------------------

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr > 0:

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outlier_count = int(
                (
                    (series < lower)
                    |
                    (series > upper)
                ).sum()
            )

            numeric_outlier_rates.append(
                safe_divide(
                    outlier_count,
                    len(series),
                )
            )

        else:

            numeric_outlier_rates.append(
                0.0
            )

        # ----------------------------------------------------
        # SKEWNESS
        # ----------------------------------------------------

        skew_value = float(
            series.skew()
        )

        numeric_skews.append(
            abs(
                finite(skew_value)
            )
        )

        # ----------------------------------------------------
        # UNIQUE VALUE RATIO
        # ----------------------------------------------------

        numeric_unique_ratios.append(
            safe_divide(
                series.nunique(),
                len(series),
            )
        )

    # --------------------------------------------------------
    # AGGREGATED NUMERIC FEATURES
    # --------------------------------------------------------

    if numeric_outlier_rates:

        outlier_rate = float(
            np.mean(
                numeric_outlier_rates
            )
        )

    else:

        outlier_rate = 0.0

    if numeric_skews:

        mean_numeric_skew_abs = float(
            np.mean(
                numeric_skews
            )
        )

    else:

        mean_numeric_skew_abs = 0.0

    if numeric_unique_ratios:

        mean_numeric_unique_ratio = float(
            np.mean(
                numeric_unique_ratios
            )
        )

    else:

        mean_numeric_unique_ratio = 0.0

    # ========================================================
    # CATEGORICAL FEATURES
    # ========================================================

    numeric_text_count = 0
    inconsistent_category_count = 0

    categorical_cardinalities = []
    categorical_unique_ratios = []

    for col in categorical_cols:

        # Convert values to clean strings.
        s = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if len(s) == 0:
            continue

        # ----------------------------------------------------
        # CARDINALITY
        # ----------------------------------------------------

        unique_count = s.nunique()

        categorical_cardinalities.append(
            float(unique_count)
        )

        # ----------------------------------------------------
        # UNIQUE RATIO
        # ----------------------------------------------------

        categorical_unique_ratios.append(
            safe_divide(
                unique_count,
                len(s),
            )
        )

        # ----------------------------------------------------
        # NUMERIC-LOOKING TEXT
        # ----------------------------------------------------

        converted = pd.to_numeric(
            s.str.replace(
                ",",
                "",
                regex=False,
            ),
            errors="coerce",
        )

        if (
            len(s) >= 5
            and converted.notna().mean() >= 0.90
        ):

            numeric_text_count += 1

        # ----------------------------------------------------
        # CATEGORICAL INCONSISTENCY
        #
        # Examples:
        #   Male
        #   male
        #   MALE
        #
        # These represent the same category semantically
        # but appear with different casing.
        # ----------------------------------------------------

        normalized_categories = (
            s.str.strip()
            .str.casefold()
        )

        if (
            normalized_categories.nunique()
            < s.nunique()
        ):

            inconsistent_category_count += 1

    # --------------------------------------------------------
    # AGGREGATED CATEGORICAL FEATURES
    # --------------------------------------------------------

    numeric_text_ratio = safe_divide(
        numeric_text_count,
        columns,
    )

    categorical_inconsistency_ratio = safe_divide(
        inconsistent_category_count,
        columns,
    )

    if categorical_cardinalities:

        mean_categorical_cardinality = float(
            np.mean(
                categorical_cardinalities
            )
        )

    else:

        mean_categorical_cardinality = 0.0

    if categorical_unique_ratios:

        mean_categorical_unique_ratio = float(
            np.mean(
                categorical_unique_ratios
            )
        )

    else:

        mean_categorical_unique_ratio = 0.0

    # ========================================================
    # FINANCE SEMANTIC FEATURES
    # ========================================================

    semantic_presence = {
        group: float(
            matches_group(
                df.columns,
                keywords,
            )
        )
        for group, keywords
        in FINANCE_GROUPS.items()
    }

    # ========================================================
    # TARGET FEATURES
    # ========================================================

    target_present = 0.0
    target_missing_rate = 0.0
    target_unique_ratio = 0.0
    target_class_count = 0.0
    class_imbalance_ratio = 0.0
    target_skew = 0.0

    # --------------------------------------------------------
    # Check whether target exists
    # --------------------------------------------------------

    if (
        target is not None
        and target in df.columns
    ):

        target_present = 1.0

        target_series = df[target]

        # ----------------------------------------------------
        # TARGET MISSING RATE
        # ----------------------------------------------------

        target_missing_rate = float(
            target_series.isna().mean()
        )

        clean_target = (
            target_series
            .dropna()
        )

        if len(clean_target) > 0:

            # ------------------------------------------------
            # TARGET UNIQUE RATIO
            # ------------------------------------------------

            target_unique_ratio = safe_divide(
                clean_target.nunique(),
                len(clean_target),
            )

            # =================================================
            # CLASSIFICATION
            # =================================================

            if task == "Classification":

                counts = (
                    clean_target
                    .value_counts()
                )

                target_class_count = float(
                    clean_target.nunique()
                )

                # ------------------------------------------------
                # CLASS IMBALANCE
                #
                # min class / max class
                #
                # Example:
                # class A = 800
                # class B = 200
                #
                # imbalance ratio = 200 / 800 = 0.25
                # ------------------------------------------------

                if len(counts) >= 2:

                    class_imbalance_ratio = safe_divide(
                        float(
                            counts.min()
                        ),
                        float(
                            counts.max()
                        ),
                    )

            # =================================================
            # REGRESSION
            # =================================================

            elif task == "Regression":

                numeric_target = pd.to_numeric(
                    clean_target,
                    errors="coerce",
                ).dropna()

                if len(numeric_target) > 1:

                    target_skew = finite(
                        float(
                            numeric_target.skew()
                        )
                    )

    # ========================================================
    # FINAL FEATURE DICTIONARY
    # ========================================================

    features = {

        # Dataset structure
        "row_count": float(rows),
        "column_count": float(columns),
        "log_row_count": float(
            np.log1p(rows)
        ),

        "numeric_ratio": numeric_ratio,
        "categorical_ratio": categorical_ratio,
        "feature_to_row_ratio": feature_to_row_ratio,

        # Data quality
        "missing_rate": missing_rate,
        "duplicate_rate": duplicate_rate,
        "constant_column_ratio": constant_column_ratio,
        "outlier_rate": outlier_rate,
        "numeric_text_ratio": numeric_text_ratio,
        "categorical_inconsistency_ratio": (
            categorical_inconsistency_ratio
        ),

        # Numeric characteristics
        "mean_numeric_skew_abs": (
            mean_numeric_skew_abs
        ),

        "mean_numeric_unique_ratio": (
            mean_numeric_unique_ratio
        ),

        # Categorical characteristics
        "mean_categorical_cardinality": (
            mean_categorical_cardinality
        ),

        "mean_categorical_unique_ratio": (
            mean_categorical_unique_ratio
        ),

        # Finance semantic features
        "income_feature_present": (
            semantic_presence["income"]
        ),

        "age_feature_present": (
            semantic_presence["age"]
        ),

        "loan_feature_present": (
            semantic_presence["loan"]
        ),

        "credit_feature_present": (
            semantic_presence["credit"]
        ),

        "debt_feature_present": (
            semantic_presence["debt"]
        ),

        "employment_feature_present": (
            semantic_presence["employment"]
        ),

        "transaction_feature_present": (
            semantic_presence["transaction"]
        ),

        "interest_feature_present": (
            semantic_presence["interest"]
        ),

        "term_feature_present": (
            semantic_presence["term"]
        ),

        "customer_feature_present": (
            semantic_presence["customer"]
        ),

        # Target characteristics
        "target_present": target_present,

        "target_missing_rate": (
            target_missing_rate
        ),

        "target_unique_ratio": (
            target_unique_ratio
        ),

        "target_class_count": (
            target_class_count
        ),

        "class_imbalance_ratio": (
            class_imbalance_ratio
        ),

        "target_skew": target_skew,
    }

    # ========================================================
    # FINAL SAFETY CHECK
    # ========================================================

    # Make sure every expected feature exists.
    for name in FEATURE_NAMES:

        if name not in features:
            features[name] = 0.0

        features[name] = finite(
            features[name]
        )

    # Return features in exactly the same
    # order every time.
    return {
        name: float(
            features[name]
        )
        for name in FEATURE_NAMES
    }


# ============================================================
# CONVERT FEATURE DICTIONARY TO ML VECTOR
# ============================================================

def features_to_vector(
    features: Dict[str, float],
):
    """
    Convert the fixed feature dictionary into a NumPy vector.

    Returns
    -------
    names:
        Ordered list of feature names.

    vector:
        Numerical NumPy array suitable for ML models.
    """

    names = list(
        FEATURE_NAMES
    )

    vector = np.array(
        [
            features[name]
            for name in names
        ],
        dtype=float,
    )

    return names, vector