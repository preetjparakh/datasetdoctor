import re
import numpy as np
import pandas as pd


def _severity_from_percentage(pct):
    if pct >= 50:
        return "Critical"
    if pct >= 20:
        return "High"
    if pct >= 5:
        return "Medium"
    if pct > 0:
        return "Low"
    return "Info"


def detect_missing(df):
    issues = []

    for col in df.columns:
        missing = int(df[col].isna().sum())
        if missing == 0:
            continue

        pct = missing / len(df) * 100
        severity = _severity_from_percentage(pct)

        issues.append(
            {
                "category": "Missing Values",
                "severity": severity,
                "title": "Missing values detected",
                "column": str(col),
                "details": f"{missing:,} missing values ({pct:.2f}%).",
                "metric": pct,
            }
        )

    return issues


def detect_duplicates(df):
    count = int(df.duplicated().sum())

    if count == 0:
        return []

    pct = count / len(df) * 100
    severity = "High" if pct >= 10 else "Medium" if pct >= 2 else "Low"

    return [
        {
            "category": "Duplicates",
            "severity": severity,
            "title": "Exact duplicate rows detected",
            "column": "",
            "details": f"{count:,} duplicate rows ({pct:.2f}%).",
            "metric": pct,
        }
    ]


def detect_empty_and_constant_columns(df):
    issues = []

    for col in df.columns:
        s = df[col]
        non_null = int(s.notna().sum())
        unique = int(s.nunique(dropna=True))

        if non_null == 0:
            issues.append(
                {
                    "category": "Column Quality",
                    "severity": "Critical",
                    "title": "Completely empty column",
                    "column": str(col),
                    "details": "The column contains no usable values.",
                    "metric": 100.0,
                }
            )
        elif unique <= 1:
            issues.append(
                {
                    "category": "Column Quality",
                    "severity": "High",
                    "title": "Constant column",
                    "column": str(col),
                    "details": f"Only {unique} unique non-null value(s).",
                    "metric": unique,
                }
            )
        else:
            # Near-constant: one value dominates >= 99.5% of non-null rows.
            vc = s.value_counts(dropna=True, normalize=True)
            if len(vc) > 0 and float(vc.iloc[0]) >= 0.995:
                issues.append(
                    {
                        "category": "Column Quality",
                        "severity": "Medium",
                        "title": "Near-constant column",
                        "column": str(col),
                        "details": f"Most frequent value represents {vc.iloc[0] * 100:.2f}% of non-null values.",
                        "metric": float(vc.iloc[0] * 100),
                    }
                )

    return issues


def detect_id_like_columns(df, target=None):
    issues = []

    for col in df.columns:
        if col == target:
            continue

        s = df[col]
        unique_ratio = s.nunique(dropna=True) / max(len(df), 1)

        name = str(col).lower().strip()
        name_signal = bool(
            re.search(
                r"(^id$|_id$|id_|customer.?id|user.?id|account.?id|"
                r"transaction.?id|record.?id|uuid|identifier)",
                name,
            )
        )

        if unique_ratio >= 0.98 and name_signal:
            issues.append(
                {
                    "category": "Feature Quality",
                    "severity": "Medium",
                    "title": "Potential identifier column",
                    "column": str(col),
                    "details": f"{unique_ratio * 100:.2f}% unique values and identifier-like name.",
                    "metric": unique_ratio * 100,
                }
            )
        elif unique_ratio >= 0.995 and not pd.api.types.is_numeric_dtype(s):
            issues.append(
                {
                    "category": "Feature Quality",
                    "severity": "Low",
                    "title": "Potential high-cardinality identifier",
                    "column": str(col),
                    "details": f"{unique_ratio * 100:.2f}% unique categorical values.",
                    "metric": unique_ratio * 100,
                }
            )

    return issues


def detect_numeric_outliers(df, target=None):
    issues = []

    for col in df.select_dtypes(include=np.number).columns:
        if col == target:
            continue

        s = df[col].dropna()
        if len(s) < 5 or s.nunique() < 4:
            continue

        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(((s < lower) | (s > upper)).sum())
        pct = count / len(s) * 100

        if count > 0:
            severity = "High" if pct >= 10 else "Medium" if pct >= 3 else "Low"

            issues.append(
                {
                    "category": "Outliers",
                    "severity": severity,
                    "title": "Potential numerical outliers",
                    "column": str(col),
                    "details": f"{count:,} values ({pct:.2f}%) outside the IQR fences.",
                    "metric": pct,
                    "lower_fence": float(lower),
                    "upper_fence": float(upper),
                }
            )

    return issues


def detect_categorical_inconsistency(df, target=None):
    issues = []

    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        if col == target:
            continue

        s = df[col].dropna().astype(str)
        if len(s) == 0:
            continue

        # Compare values after basic whitespace/case normalization.
        normalized = s.str.strip().str.casefold()
        groups = pd.DataFrame(
            {"raw": s, "normalized": normalized}
        ).groupby("normalized")["raw"].nunique()

        suspicious = groups[groups > 1]

        if len(suspicious) > 0:
            examples = []
            for norm_value in suspicious.index[:5]:
                variants = (
                    s[normalized == norm_value]
                    .drop_duplicates()
                    .tolist()
                )
                examples.append(" / ".join(map(str, variants[:5])))

            issues.append(
                {
                    "category": "Categorical Consistency",
                    "severity": "Medium",
                    "title": "Potentially inconsistent categorical values",
                    "column": str(col),
                    "details": f"{len(suspicious)} normalized groups have multiple raw representations. Examples: "
                    + "; ".join(examples),
                    "metric": int(len(suspicious)),
                }
            )

    return issues


def detect_numeric_looking_text(df, target=None):
    issues = []

    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col == target:
            continue

        s = df[col].dropna().astype(str).str.strip()
        if len(s) < 5:
            continue

        numeric = pd.to_numeric(
            s.str.replace(",", "", regex=False),
            errors="coerce",
        )

        ratio = numeric.notna().mean()

        if ratio >= 0.90:
            issues.append(
                {
                    "category": "Data Types",
                    "severity": "Medium",
                    "title": "Numeric-looking values stored as text",
                    "column": str(col),
                    "details": f"{ratio * 100:.2f}% of non-null values can be parsed as numeric.",
                    "metric": ratio * 100,
                }
            )

    return issues


def detect_class_imbalance(df, target=None, task="None / Exploratory"):
    if task != "Classification" or target is None or target not in df.columns:
        return []

    y = df[target].dropna()
    if len(y) < 2:
        return []

    counts = y.value_counts()
    if len(counts) < 2:
        return [
            {
                "category": "ML Readiness",
                "severity": "Critical",
                "title": "Target has fewer than two classes",
                "column": str(target),
                "details": "A classification target must contain at least two classes.",
                "metric": 100.0,
            }
        ]

    ratio = counts.iloc[0] / counts.iloc[-1]

    if ratio >= 10:
        severity = "High"
    elif ratio >= 5:
        severity = "Medium"
    elif ratio >= 2:
        severity = "Low"
    else:
        return []

    distribution = ", ".join(
        f"{str(k)}={v / len(y) * 100:.1f}%"
        for k, v in counts.items()
    )

    return [
        {
            "category": "ML Readiness",
            "severity": severity,
            "title": "Class imbalance detected",
            "column": str(target),
            "details": f"Majority/minority ratio ≈ {ratio:.2f}. Distribution: {distribution}.",
            "metric": float(ratio),
        }
    ]


def detect_target_leakage(df, target=None, task="None / Exploratory"):
    if target is None or target not in df.columns:
        return []

    issues = []

    if task == "Classification":
        y = df[target]

        for col in df.select_dtypes(include=np.number).columns:
            if col == target:
                continue

            tmp = pd.concat([df[col], y], axis=1).dropna()
            if len(tmp) < 10 or tmp[col].nunique() < 2:
                continue

            try:
                corr = abs(tmp[col].corr(pd.factorize(tmp[target])[0]))
            except Exception:
                continue

            if pd.notna(corr) and corr >= 0.95:
                issues.append(
                    {
                        "category": "ML Readiness",
                        "severity": "High",
                        "title": "Potential target leakage",
                        "column": str(col),
                        "details": f"Very strong association with target detected (signal ≈ {corr:.3f}). Investigate whether this feature is available before prediction time.",
                        "metric": float(corr),
                    }
                )

    elif task == "Regression":
        y = pd.to_numeric(df[target], errors="coerce")

        for col in df.select_dtypes(include=np.number).columns:
            if col == target:
                continue

            tmp = pd.concat([df[col], y], axis=1).dropna()
            if len(tmp) < 10 or tmp[col].nunique() < 2:
                continue

            corr = tmp[col].corr(tmp[target])
            if pd.notna(corr) and abs(corr) >= 0.98:
                issues.append(
                    {
                        "category": "ML Readiness",
                        "severity": "High",
                        "title": "Potential target leakage",
                        "column": str(col),
                        "details": f"Very strong correlation with target ({corr:.3f}). Investigate whether the feature contains target-derived information.",
                        "metric": float(abs(corr)),
                    }
                )

    # Target-name signal: columns that look like post-outcome fields.
    target_tokens = set(re.findall(r"[a-z0-9]+", str(target).lower()))
    for col in df.columns:
        if col == target:
            continue

        name = str(col).lower()
        if any(
            token in name
            for token in [
                "outcome",
                "result",
                "status_after",
                "default_status",
                "final_status",
                "target",
                "label",
            ]
        ):
            if not any(token in name for token in target_tokens):
                issues.append(
                    {
                        "category": "ML Readiness",
                        "severity": "Medium",
                        "title": "Potential post-outcome feature",
                        "column": str(col),
                        "details": "Column name suggests it may contain information created after the prediction outcome.",
                        "metric": 1,
                    }
                )

    return issues


def detect_small_dataset(df, task="None / Exploratory"):
    n = len(df)
    if n < 100:
        severity = "High"
    elif n < 500:
        severity = "Medium"
    elif n < 1000:
        severity = "Low"
    else:
        return []

    return [
        {
            "category": "Dataset Structure",
            "severity": severity,
            "title": "Small dataset",
            "column": "",
            "details": f"Only {n:,} rows are available. Model evaluation may be unstable, especially for classification.",
            "metric": n,
        }
    ]


def run_all_detectors(df, target=None, task="None / Exploratory"):
    issues = []

    detectors = [
        detect_missing,
        detect_duplicates,
        detect_empty_and_constant_columns,
        lambda x: detect_id_like_columns(x, target),
        lambda x: detect_numeric_outliers(x, target),
        lambda x: detect_categorical_inconsistency(x, target),
        lambda x: detect_numeric_looking_text(x, target),
        lambda x: detect_class_imbalance(x, target, task),
        lambda x: detect_target_leakage(x, target, task),
        lambda x: detect_small_dataset(x, task),
    ]

    for detector in detectors:
        issues.extend(detector(df))

    return issues
