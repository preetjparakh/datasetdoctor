import argparse
import json
import os
import random

import numpy as np
import pandas as pd

from core.detectors import run_all_detectors


ISSUE_TYPES = [
    "missing_values",
    "duplicates",
    "outliers",
    "categorical_inconsistency",
    "numeric_looking_text",
]


# Used only when a dataset has no suitable real categorical column.
# This column exists solely inside the controlled Phase 1.5 benchmark.
SYNTHETIC_CATEGORICAL_COLUMN = "__phase15_categorical_control__"


# ============================================================
# DATA LOADING
# ============================================================

def load_data(path):

    if path.lower().endswith(".xlsx"):
        return pd.read_excel(path)

    if not path.lower().endswith(".csv"):
        raise ValueError("Use CSV or XLSX.")

    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]

    separators = [
        ",",
        ";",
        "\t",
        "|",
    ]

    errors = []

    for encoding in encodings:

        for separator in separators:

            try:

                df = pd.read_csv(
                    path,
                    encoding=encoding,
                    sep=separator,
                )

                if (
                    separator == ","
                    and df.shape[1] == 1
                ):
                    continue

                print(
                    f"Loaded dataset using "
                    f"encoding={encoding}, "
                    f"separator={repr(separator)}"
                )

                return df

            except Exception as e:

                errors.append(
                    f"{encoding}/{repr(separator)}: {e}"
                )

    raise ValueError(
        "Could not decode the CSV.\n"
        + "\n".join(errors[-10:])
    )


# ============================================================
# DETECTOR OUTPUT MAPPING
# ============================================================

def map_detector_output(issues):

    detected = {
        issue: {
            "detected": False,
            "columns": [],
        }
        for issue in ISSUE_TYPES
    }

    for item in issues:

        category = item.get(
            "category",
            ""
        )

        column = item.get(
            "column",
            ""
        )

        title = str(
            item.get(
                "title",
                ""
            )
        ).lower()

        # --------------------------------------------------
        # Missing values
        # --------------------------------------------------

        if category == "Missing Values":

            detected[
                "missing_values"
            ]["detected"] = True

            if column:

                detected[
                    "missing_values"
                ]["columns"].append(
                    str(column)
                )

        # --------------------------------------------------
        # Duplicates
        # --------------------------------------------------

        elif category == "Duplicates":

            detected[
                "duplicates"
            ]["detected"] = True

        # --------------------------------------------------
        # Outliers
        # --------------------------------------------------

        elif category == "Outliers":

            detected[
                "outliers"
            ]["detected"] = True

            if column:

                detected[
                    "outliers"
                ]["columns"].append(
                    str(column)
                )

        # --------------------------------------------------
        # Categorical inconsistency
        # --------------------------------------------------

        elif category == "Categorical Consistency":

            detected[
                "categorical_inconsistency"
            ]["detected"] = True

            if column:

                detected[
                    "categorical_inconsistency"
                ]["columns"].append(
                    str(column)
                )

        # --------------------------------------------------
        # Numeric-looking text
        # --------------------------------------------------

        elif (
            category == "Data Types"
            and "numeric-looking" in title
        ):

            detected[
                "numeric_looking_text"
            ]["detected"] = True

            if column:

                detected[
                    "numeric_looking_text"
                ]["columns"].append(
                    str(column)
                )

    return detected


# ============================================================
# COLUMN SELECTION
# ============================================================

def choose_missing_column(df):

    candidates = [
        c
        for c in df.columns
        if df[c].isna().sum() == 0
        and df[c].notna().sum() >= 20
    ]

    if not candidates:
        return None

    candidates.sort(
        key=lambda c: df[c].nunique(),
        reverse=True,
    )

    return candidates[0]


def choose_numeric_column(df):

    candidates = []

    for col in df.select_dtypes(
        include=np.number
    ).columns:

        series = df[col].dropna()

        if len(series) >= 30:

            if series.nunique() >= 10:

                candidates.append(col)

    if not candidates:
        return None

    candidates.sort(
        key=lambda c: df[c].nunique(),
        reverse=True,
    )

    return candidates[0]

def choose_categorical_column(df):

    candidates = []

    # --------------------------------------------------------
    # Look for genuine categorical/string columns.
    #
    # We deliberately avoid requiring <= 100 unique values
    # as an absolute rule. Some legitimate categorical
    # datasets can have more categories.
    # --------------------------------------------------------

    for col in df.select_dtypes(
        include=[
            "object",
            "string",
            "category",
        ]
    ).columns:

        series = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if len(series) < 30:
            continue

        unique_count = series.nunique()

        if unique_count < 2:
            continue

        # ----------------------------------------------------
        # Avoid ID-like columns.
        #
        # If almost every row has a unique value, this is
        # probably an identifier rather than a categorical
        # feature.
        # ----------------------------------------------------

        uniqueness_ratio = (
            unique_count / len(series)
        )

        if uniqueness_ratio >= 0.90:
            continue

        candidates.append(
            (
                col,
                unique_count,
                uniqueness_ratio,
            )
        )

    if not candidates:
        return None

    # --------------------------------------------------------
    # Prefer low-cardinality categorical columns.
    # --------------------------------------------------------

    candidates.sort(
        key=lambda x: (
            x[2],
            x[1],
        )
    )

    return candidates[0][0]

# ============================================================
# ISSUE-SPECIFIC CLEAN BASELINE
# ============================================================

def make_issue_clean_baseline(
    df,
    issue_type,
):

    clean = df.copy()

    if issue_type == "missing_values":

        clean = (
            clean
            .dropna(
                axis=0,
                how="any",
            )
            .reset_index(
                drop=True
            )
        )

    elif issue_type == "duplicates":

        clean = (
            clean
            .drop_duplicates(
                keep="first"
            )
            .reset_index(
                drop=True
            )
        )

    elif issue_type == "numeric_looking_text":

        # The detector searches object/string columns.
        # Therefore the negative baseline must convert
        # genuinely numeric-looking text columns into
        # numeric dtype.

        for col in clean.select_dtypes(
            include=[
                "object",
                "string",
            ]
        ).columns:

            s = (
                clean[col]
                .dropna()
                .astype(str)
                .str.strip()
            )

            if len(s) < 5:
                continue

            numeric = pd.to_numeric(
                s.str.replace(
                    ",",
                    "",
                    regex=False,
                ),
                errors="coerce",
            )

            ratio = numeric.notna().mean()

            if ratio >= 0.90:

                clean[col] = pd.to_numeric(
                    clean[col]
                    .astype(str)
                    .str.replace(
                        ",",
                        "",
                        regex=False,
                    ),
                    errors="coerce",
                )

    elif issue_type == "categorical_inconsistency":

        # First look for a genuine categorical column.
        real_categorical_column = choose_categorical_column(clean)

        if real_categorical_column is None:

            # Some perfectly valid ML datasets are entirely numeric
            # or contain only ID-like text columns. The categorical
            # detector should still be benchmarkable without changing
            # the user's source dataset, so create a clearly marked
            # temporary categorical control column for Phase 1.5 only.
            clean[SYNTHETIC_CATEGORICAL_COLUMN] = [
                "category_a" if i % 2 == 0 else "category_b"
                for i in range(len(clean))
            ]

        categorical_columns = clean.select_dtypes(
            include=[
                "object",
                "string",
                "category",
            ]
        ).columns

        for col in categorical_columns:

            # The detector treats case/whitespace variants
            # as inconsistent, so normalize both.

            clean[col] = (
                clean[col]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

    elif issue_type == "outliers":

        numeric_columns = (
            clean.select_dtypes(
                include=np.number
            ).columns
        )

        for col in numeric_columns:

            series = clean[col]

            if series.notna().sum() < 30:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            if iqr <= 0:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            clean[col] = series.clip(
                lower=lower,
                upper=upper,
            )

    return clean


# ============================================================
# CORRUPTION INJECTORS
# ============================================================

def inject_missing(
    df,
    rng,
):

    df = df.copy()

    column = choose_missing_column(df)

    if column is None:
        return df, None

    valid_indices = df.index[
        df[column].notna()
    ].tolist()

    count = max(
        1,
        int(len(valid_indices) * 0.05),
    )

    selected = rng.sample(
        valid_indices,
        min(
            count,
            len(valid_indices),
        ),
    )

    df.loc[
        selected,
        column,
    ] = np.nan

    return df, {
        "issue_type": "missing_values",
        "column": str(column),
        "rows": [
            int(x)
            for x in selected
        ],
        "count": len(selected),
    }


def inject_duplicates(
    df,
    rng,
):

    df = df.copy()

    if len(df) < 20:
        return df, None

    count = max(
        1,
        int(len(df) * 0.02),
    )

    selected = rng.sample(
        list(df.index),
        min(
            count,
            len(df),
        ),
    )

    duplicated_rows = df.loc[
        selected
    ].copy()

    df = pd.concat(
        [
            df,
            duplicated_rows,
        ],
        ignore_index=True,
    )

    return df, {
        "issue_type": "duplicates",
        "source_rows": [
            int(x)
            for x in selected
        ],
        "count": len(selected),
    }


def inject_outliers(
    df,
    rng,
):

    df = df.copy()

    column = choose_numeric_column(df)

    if column is None:
        return df, None

    # Work on a floating-point copy so that a decimal
    # outlier can safely be inserted into integer columns.

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    ).astype(float)

    series = df[column].dropna()

    if len(series) < 30:
        return df, None

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    if not np.isfinite(iqr) or iqr <= 0:
        return df, None

    valid_indices = series.index.tolist()

    count = max(
        1,
        int(len(valid_indices) * 0.01),
    )

    selected = rng.sample(
        valid_indices,
        min(
            count,
            len(valid_indices),
        ),
    )

    outlier_value = float(
        q3 + 10 * iqr
    )

    for index in selected:

        df.loc[
            index,
            column,
        ] = outlier_value

    return df, {
        "issue_type": "outliers",
        "column": str(column),
        "rows": [
            int(x)
            for x in selected
        ],
        "count": len(selected),
        "outlier_value": outlier_value,
    }


def inject_categorical_inconsistency(
    df,
    rng,
):

    df = df.copy()

    column = choose_categorical_column(df)

    if column is None:
        return df, None

    series = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    if len(series) < 30:
        return df, None

    # --------------------------------------------------------
    # IMPORTANT CHANGE
    #
    # We only need TWO occurrences of a category.
    #
    # One occurrence stays unchanged.
    # One occurrence becomes a different raw
    # representation that has the SAME normalized value.
    #
    # Example:
    #
    #       male
    #       MALE
    #
    # Detector normalization:
    #
    #       male
    #       male
    #
    # Therefore the detector must flag it.
    # --------------------------------------------------------

    value_counts = series.value_counts()

    candidates = [
        value
        for value, count in value_counts.items()
        if count >= 2
        and str(value).strip() != ""
    ]

    if not candidates:
        return df, None

    # Prefer the most frequent category for a stable
    # positive control.

    candidates.sort(
        key=lambda value: value_counts[value],
        reverse=True,
    )

    base_value = str(
        candidates[0]
    )

    candidate_indices = series[
        series == base_value
    ].index.tolist()

    # We need at least two:
    #
    # one original
    # one corrupted

    if len(candidate_indices) < 2:
        return df, None

    # --------------------------------------------------------
    # Corrupt exactly one value.
    #
    # This guarantees that at least one original
    # representation remains.
    # --------------------------------------------------------

    selected = [
        rng.choice(candidate_indices)
    ]

    # --------------------------------------------------------
    # Create a different raw representation that becomes
    # identical after strip + casefold normalization.
    # --------------------------------------------------------

    if base_value.islower():

        corrupted_value = (
            base_value.upper()
        )

    elif base_value.isupper():

        corrupted_value = (
            base_value.lower()
        )

    else:

        corrupted_value = (
            base_value.swapcase()
        )

    # If case conversion somehow produces the same value,
    # use whitespace variation instead.

    if (
        corrupted_value == base_value
        or corrupted_value.strip()
        == base_value.strip()
    ):

        corrupted_value = (
            " "
            + base_value
            + " "
        )

    # Make sure the column can hold arbitrary strings.

    df[column] = df[column].astype(object)

    for index in selected:

        df.loc[
            index,
            column,
        ] = corrupted_value

    return df, {
        "issue_type":
            "categorical_inconsistency",

        "column":
            str(column),

        "rows": [
            int(x)
            for x in selected
        ],

        "count":
            len(selected),

        "original_value":
            str(base_value),

        "corrupted_value":
            str(corrupted_value),
    }


def inject_numeric_looking_text(
    df,
    rng,
):

    df = df.copy()

    column = choose_numeric_column(df)

    if column is None:
        return df, None

    original = df[column].copy()

    df[column] = df[column].astype(object)

    valid_indices = original[
        original.notna()
    ].index.tolist()

    if not valid_indices:
        return df, None

    count = max(
        1,
        int(len(valid_indices) * 0.05),
    )

    selected = rng.sample(
        valid_indices,
        min(
            count,
            len(valid_indices),
        ),
    )

    for index in selected:

        value = original.loc[index]

        df.loc[
            index,
            column,
        ] = str(value)

    return df, {
        "issue_type":
            "numeric_looking_text",

        "column":
            str(column),

        "rows": [
            int(x)
            for x in selected
        ],

        "count":
            len(selected),
    }


INJECTORS = {

    "missing_values":
        inject_missing,

    "duplicates":
        inject_duplicates,

    "outliers":
        inject_outliers,

    "categorical_inconsistency":
        inject_categorical_inconsistency,

    "numeric_looking_text":
        inject_numeric_looking_text,
}


# ============================================================
# EVALUATION
# ============================================================

def evaluate_detection(
    issue_type,
    truth,
    detected,
):

    ground_truth = truth is not None

    detector_detected = (
        detected["detected"]
    )

    if (
        ground_truth
        and detector_detected
    ):

        result = "TP"

    elif (
        ground_truth
        and not detector_detected
    ):

        result = "FN"

    elif (
        not ground_truth
        and detector_detected
    ):

        result = "FP"

    else:

        result = "TN"

    target_column = None

    if truth is not None:

        target_column = truth.get(
            "column"
        )

    detected_columns = detected.get(
        "columns",
        []
    )

    correct_column = False

    if target_column:

        correct_column = (
            target_column
            in detected_columns
        )

    return {

        "result":
            result,

        "ground_truth":
            int(ground_truth),

        "detected":
            int(detector_detected),

        "target_column":
            target_column,

        "detected_columns":
            detected_columns,

        "correct_column":
            int(correct_column),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # ARGUMENTS
    # --------------------------------------------------------

    parser = argparse.ArgumentParser(
        description=(
            "Dataset Doctor Phase 1.5 "
            "controlled evaluation"
        )
    )

    parser.add_argument(
        "dataset"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--task",
        default="EDA / Exploratory",
        choices=[
            "Classification",
            "Regression",
            "EDA / Exploratory",
        ],
    )

    parser.add_argument(
        "--target",
        default=None,
    )

    parser.add_argument(
        "--output",
        default="phase1_5_results",
    )

    args = parser.parse_args()

    if args.runs < 1:
        raise ValueError(
            "--runs must be at least 1."
        )

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    os.makedirs(
        args.output,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    df = load_data(
        args.dataset
    )

    if len(df) < 100:

        raise ValueError(
            "Use a dataset with at least 100 rows."
        )

    # --------------------------------------------------------
    # REPRESENTATIVE SAMPLE
    # --------------------------------------------------------

    MAX_ROWS = 50000

    if len(df) > MAX_ROWS:

        df = df.sample(
            n=MAX_ROWS,
            random_state=42,
        ).reset_index(
            drop=True
        )

        print(
            f"Using representative "
            f"sample of {len(df):,} rows."
        )

    else:

        print(
            f"Using all {len(df):,} rows."
        )

    # --------------------------------------------------------
    # BASELINE ANALYSIS
    # --------------------------------------------------------

    baseline_issues = run_all_detectors(
        df,
        target=args.target,
        task=args.task,
    )

    baseline_detection = (
        map_detector_output(
            baseline_issues
        )
    )

    print(
        "\nBaseline analysis complete."
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    results = []

    run_metadata = []

    # Track actual runs.
    run_counts = {
        issue_type: {
            "positive": 0,
            "negative": 0,
            "skipped_positive": 0,
        }
        for issue_type in ISSUE_TYPES
    }

    # --------------------------------------------------------
    # POSITIVE + NEGATIVE CONTROLS
    # --------------------------------------------------------

    for issue_index, issue_type in enumerate(
        ISSUE_TYPES
    ):

        print(
            f"\nTesting: {issue_type}"
        )

        issue_clean_df = (
            make_issue_clean_baseline(
                df,
                issue_type,
            )
        )

        evaluation_source = (
            "synthetic_control"
            if SYNTHETIC_CATEGORICAL_COLUMN in issue_clean_df.columns
            else "dataset"
        )

        if evaluation_source == "synthetic_control":
            print(
                "Using a temporary synthetic categorical control column "
                "for this detector benchmark."
            )

        if len(issue_clean_df) < 100:

            raise RuntimeError(
                f"{issue_type}: "
                f"not enough clean rows "
                f"after preprocessing."
            )

        # ====================================================
        # POSITIVE CONTROL
        # ====================================================

        for run in range(
            args.runs
        ):

            rng = random.Random(
                1000
                + issue_index * 10000
                + run
            )

            corrupted, truth = (
                INJECTORS[
                    issue_type
                ](
                    issue_clean_df.copy(),
                    rng,
                )
            )

            # ------------------------------------------------
            # IMPORTANT:
            # Never silently skip a positive control.
            # A controlled evaluation must actually create
            # the corruption it claims to test.
            # ------------------------------------------------

            if truth is None:

                run_counts[
                    issue_type
                ]["skipped_positive"] += 1

                # This should only happen when the dataset genuinely
                # cannot support the requested corruption type. Do not
                # manufacture data for other issue types. Record the
                # issue as not-applicable and move to the next detector.
                print(
                    f"Not applicable: {issue_type} "
                    f"(positive control could not be generated)."
                )

                break

            issues = run_all_detectors(
                corrupted,
                target=args.target,
                task=args.task,
            )

            detected = (
                map_detector_output(
                    issues
                )
            )

            evaluation = (
                evaluate_detection(
                    issue_type,
                    truth,
                    detected[
                        issue_type
                    ],
                )
            )

            evaluation.update({

                "run":
                    run,

                "control":
                    "positive",

                "issue_type":
                    issue_type,

                "baseline_detected":
                    0,

                "baseline_columns":
                    [],

                "evaluation_source":
                    evaluation_source,
            })

            results.append(
                evaluation
            )

            run_metadata.append({

                "run":
                    run,

                "control":
                    "positive",

                "issue_type":
                    issue_type,

                "evaluation_source":
                    evaluation_source,

                "ground_truth":
                    truth,

                "detected":
                    detected[
                        issue_type
                    ],
            })

            run_counts[
                issue_type
            ]["positive"] += 1

        # ====================================================
        # NEGATIVE CONTROL
        # ====================================================

        # Only run negative controls if we successfully generated
        # every requested positive control. Otherwise there is no
        # meaningful positive/negative benchmark for this issue.
        if run_counts[issue_type]["positive"] != args.runs:

            print(
                f"Skipping negative controls for {issue_type}: "
                "issue is not applicable to this dataset."
            )

            continue

        for run in range(
            args.runs
        ):

            negative_df = (
                issue_clean_df.copy()
            )

            issues = run_all_detectors(
                negative_df,
                target=args.target,
                task=args.task,
            )

            detected = (
                map_detector_output(
                    issues
                )
            )

            evaluation = (
                evaluate_detection(
                    issue_type,
                    None,
                    detected[
                        issue_type
                    ],
                )
            )

            evaluation.update({

                "run":
                    run,

                "control":
                    "negative",

                "issue_type":
                    issue_type,

                "baseline_detected":
                    0,

                "baseline_columns":
                    [],

                "evaluation_source":
                    evaluation_source,
            })

            results.append(
                evaluation
            )

            run_metadata.append({

                "run":
                    run,

                "control":
                    "negative",

                "issue_type":
                    issue_type,

                "evaluation_source":
                    evaluation_source,

                "ground_truth":
                    None,

                "detected":
                    detected[
                        issue_type
                    ],
            })

            run_counts[
                issue_type
            ]["negative"] += 1

        # ----------------------------------------------------
        # PRINT ACTUAL RUN COUNTS
        # ----------------------------------------------------

        print(
            f"Completed "
            f"{run_counts[issue_type]['positive']} "
            f"positive + "
            f"{run_counts[issue_type]['negative']} "
            f"negative runs."
        )

    # --------------------------------------------------------
    # RESULTS DATAFRAME
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        os.path.join(
            args.output,
            "detailed_results.csv",
        ),
        index=False,
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    metrics = []

    for issue_type in ISSUE_TYPES:

        subset = results_df[
            results_df[
                "issue_type"
            ]
            == issue_type
        ]

        # If an issue type had no completed positive controls, it
        # is not applicable to the dataset and must not be scored
        # as a detector failure.
        if len(subset) == 0 or (
            subset["control"] == "positive"
        ).sum() < args.runs:

            metrics.append({
                "issue_type": issue_type,
                "TP": np.nan,
                "TN": np.nan,
                "FP": np.nan,
                "FN": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "column_accuracy": np.nan,
            })

            continue

        tp = int(
            (
                subset["result"]
                == "TP"
            ).sum()
        )

        tn = int(
            (
                subset["result"]
                == "TN"
            ).sum()
        )

        fp = int(
            (
                subset["result"]
                == "FP"
            ).sum()
        )

        fn = int(
            (
                subset["result"]
                == "FN"
            ).sum()
        )

        precision = (
            tp / (tp + fp)
            if tp + fp
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn
            else 0
        )

        f1 = (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
            if precision + recall
            else 0
        )

        # Column accuracy is meaningful only for issue
        # types that have a specific affected column.
        # Duplicate rows do not have one target column.

        positive_subset = subset[
            subset["control"]
            == "positive"
        ]

        if issue_type == "duplicates":

            column_accuracy = np.nan

        else:

            column_accuracy = (
                positive_subset[
                    "correct_column"
                ].mean()
                if len(positive_subset)
                else np.nan
            )

        metrics.append({

            "issue_type":
                issue_type,

            "TP":
                tp,

            "TN":
                tn,

            "FP":
                fp,

            "FN":
                fn,

            "precision":
                round(
                    precision,
                    4,
                ),

            "recall":
                round(
                    recall,
                    4,
                ),

            "f1":
                round(
                    f1,
                    4,
                ),

            "column_accuracy":
                round(
                    float(
                        column_accuracy
                    ),
                    4,
                )
                if pd.notna(
                    column_accuracy
                )
                else np.nan,
        })

    metrics_df = pd.DataFrame(
        metrics
    )

    metrics_df.to_csv(
        os.path.join(
            args.output,
            "evaluation_metrics.csv",
        ),
        index=False,
    )

    # --------------------------------------------------------
    # GROUND TRUTH
    # --------------------------------------------------------

    with open(
        os.path.join(
            args.output,
            "ground_truth.json",
        ),
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            run_metadata,
            f,
            indent=2,
            default=str,
        )

    # --------------------------------------------------------
    # RUN COUNTS
    # --------------------------------------------------------

    with open(
        os.path.join(
            args.output,
            "run_counts.json",
        ),
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            run_counts,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    macro_precision = metrics_df[
        "precision"
    ].mean()

    macro_recall = metrics_df[
        "recall"
    ].mean()

    macro_f1 = metrics_df[
        "f1"
    ].mean()

    valid_column_accuracy = (
        metrics_df[
            "column_accuracy"
        ]
        .dropna()
    )

    mean_column_accuracy = (
        valid_column_accuracy.mean()
        if len(valid_column_accuracy)
        else np.nan
    )

    # --------------------------------------------------------
    # FINAL PASS / FAIL
    # --------------------------------------------------------

    applicable_metrics = metrics_df[
        metrics_df["f1"].notna()
    ]

    all_applicable_positive_runs_complete = all(
        (
            run_counts[issue_type]["positive"] == args.runs
        )
        or (
            metrics_df.loc[
                metrics_df["issue_type"] == issue_type,
                "f1",
            ].isna().all()
        )
        for issue_type in ISSUE_TYPES
    )

    all_applicable_negative_runs_complete = all(
        (
            run_counts[issue_type]["negative"] == args.runs
        )
        or (
            metrics_df.loc[
                metrics_df["issue_type"] == issue_type,
                "f1",
            ].isna().all()
        )
        for issue_type in ISSUE_TYPES
    )

    all_f1_perfect = bool(
        len(applicable_metrics) > 0
        and (applicable_metrics["f1"] == 1.0).all()
    )

    all_precision_perfect = bool(
        len(applicable_metrics) > 0
        and (applicable_metrics["precision"] == 1.0).all()
    )

    all_recall_perfect = bool(
        len(applicable_metrics) > 0
        and (applicable_metrics["recall"] == 1.0).all()
    )

    phase_1_5_passed = (
        all_applicable_positive_runs_complete
        and all_applicable_negative_runs_complete
        and all_f1_perfect
        and all_precision_perfect
        and all_recall_perfect
    )

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 60
    )

    print(
        "DATASET DOCTOR — PHASE 1.5 v5"
    )

    print(
        "=" * 60
        + "\n"
    )

    print(
        metrics_df.to_string(
            index=False
        )
    )

    print(
        "\nMacro Precision:",
        round(
            macro_precision,
            4,
        ),
    )

    print(
        "Macro Recall   :",
        round(
            macro_recall,
            4,
        ),
    )

    print(
        "Macro F1       :",
        round(
            macro_f1,
            4,
        ),
    )

    print(
        "Mean Column Accuracy:",
        (
            round(
                float(
                    mean_column_accuracy
                ),
                4,
            )
            if pd.notna(
                mean_column_accuracy
            )
            else "N/A"
        ),
    )

    print(
        "\n"
        + "-" * 60
    )

    print(
        "RUN COMPLETENESS"
    )

    print(
        "-" * 60
    )

    for issue_type in ISSUE_TYPES:

        counts = run_counts[
            issue_type
        ]

        status = (
            "N/A"
            if counts["positive"] < args.runs
            else "APPLICABLE"
        )

        print(
            f"{issue_type}: "
            f"{counts['positive']} positive / "
            f"{counts['negative']} negative / "
            f"{status}"
        )

    print(
        "\n"
        + "-" * 60
    )

    if phase_1_5_passed:

        print(
            "PHASE 1.5 STATUS: PASS"
        )

        print(
            "All controlled detector tests passed."
        )

    else:

        print(
            "PHASE 1.5 STATUS: FAIL"
        )

        print(
            "One or more controlled detector tests failed."
        )

    print(
        "-" * 60
    )

    print(
        "\nResults saved to:",
        args.output,
    )


if __name__ == "__main__":
    main()