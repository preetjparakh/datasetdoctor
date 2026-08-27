
import numpy as np
import pandas as pd


def classification_analysis(df, target, preferences):
    y = df[target]
    clean_y = y.dropna()
    counts = clean_y.value_counts()

    summary = [
        {
            "label": "Target",
            "value": str(target),
            "interpretation": "Selected classification target.",
        },
        {
            "label": "Classes",
            "value": str(clean_y.nunique()),
            "interpretation": "Number of distinct target classes.",
        },
        {
            "label": "Missing target",
            "value": f"{int(y.isna().sum()):,}",
            "interpretation": "Rows with missing labels cannot directly train a standard supervised classifier.",
        },
    ]

    if len(counts):
        maj_pct = counts.iloc[0] / len(clean_y) * 100
        min_pct = counts.iloc[-1] / len(clean_y) * 100
        ratio = counts.iloc[0] / counts.iloc[-1]

        summary += [
            {
                "label": "Majority class",
                "value": f"{counts.iloc[0]:,} ({maj_pct:.2f}%)",
                "interpretation": "Dominant class proportion.",
            },
            {
                "label": "Minority class",
                "value": f"{counts.iloc[-1]:,} ({min_pct:.2f}%)",
                "interpretation": "Smallest class proportion.",
            },
            {
                "label": "Class balance",
                "value": f"Ratio ≈ {ratio:.2f}",
                "interpretation": (
                    "Severe imbalance; accuracy alone is insufficient."
                    if ratio >= 10 else
                    "Material imbalance; use stratification and imbalance-aware metrics."
                    if ratio >= 5 else
                    "Some imbalance is present; monitor class-level metrics."
                    if ratio >= 2 else
                    "No major imbalance detected."
                ),
            },
        ]

    return {
        "issues": [],
        "summary": summary,
        "class_distribution": [
            {
                "class": str(k),
                "count": int(v),
                "percentage": float(v / len(clean_y) * 100),
            }
            for k, v in counts.items()
        ],
        "priority": preferences.get("priority", "Balanced performance"),
    }


def regression_analysis(df, target, preferences):
    y = pd.to_numeric(df[target], errors="coerce")
    clean_y = y.dropna()
    summary = [
        {
            "label": "Target",
            "value": str(target),
            "interpretation": "Selected regression target.",
        },
        {
            "label": "Missing target",
            "value": f"{int(y.isna().sum()):,}",
            "interpretation": "Rows with missing targets cannot directly train a standard regression model.",
        },
    ]

    strong = []
    if len(clean_y):
        skew = float(clean_y.skew())
        summary += [
            {"label": "Target mean", "value": f"{clean_y.mean():.4g}",
             "interpretation": "Mean target value."},
            {"label": "Target median", "value": f"{clean_y.median():.4g}",
             "interpretation": "Median target value."},
            {"label": "Target skewness", "value": f"{skew:.3f}",
             "interpretation": (
                 "Approximately symmetric." if abs(skew) < .5 else
                 "Moderately skewed." if abs(skew) < 1 else
                 "Highly skewed; investigate whether transformation is appropriate."
             )},
        ]

        q1, q3 = clean_y.quantile([.25, .75])
        iqr = q3 - q1
        if iqr > 0:
            outlier_pct = (
                ((clean_y < q1 - 1.5 * iqr) |
                 (clean_y > q3 + 1.5 * iqr)).mean() * 100
            )
            summary.append({
                "label": "Target outlier rate",
                "value": f"{outlier_pct:.2f}%",
                "interpretation": "Share of target values outside IQR fences.",
            })

    for col in df.select_dtypes(include=np.number).columns:
        if col == target:
            continue
        pair = pd.concat([df[col], y], axis=1).dropna()
        if len(pair) >= 10:
            corr = pair[col].corr(pair[target])
            if pd.notna(corr) and abs(corr) >= .90:
                strong.append({"feature": str(col), "correlation": float(corr)})

    return {
        "issues": (
            [{
                "category": "ML Readiness",
                "severity": "Medium",
                "title": "Strong feature-target relationships",
                "column": "",
                "details": (
                    f"{len(strong)} numerical feature(s) have |correlation| >= 0.90. "
                    "This is not automatically leakage; investigate the data-generating process."
                ),
                "metric": len(strong),
            }]
            if strong else []
        ),
        "summary": summary + [{
            "label": "Priority",
            "value": preferences.get("priority", "Balanced performance"),
            "interpretation": "Retained for Phase 2 model evaluation.",
        }],
        "target_distribution": clean_y.head(10000).tolist(),
        "strong_correlations": strong,
    }


def eda_analysis(df, target, preferences):
    return {
        "issues": [],
        "summary": [
            {"label": "Dataset size", "value": f"{len(df):,} × {len(df.columns)}",
             "interpretation": "Rows × columns."},
            {"label": "Numerical features",
             "value": str(len(df.select_dtypes(include="number").columns)),
             "interpretation": "Numerical columns detected."},
            {"label": "Categorical features",
             "value": str(len(df.select_dtypes(include=["object", "string", "category"]).columns)),
             "interpretation": "Categorical/text columns detected."},
            {"label": "Missing cells",
             "value": f"{int(df.isna().sum().sum()):,}",
             "interpretation": "Total missing cells."},
            {"label": "Duplicate rows",
             "value": f"{int(df.duplicated().sum()):,}",
             "interpretation": "Exact duplicate rows."},
        ],
        "priority": preferences.get("priority", "Overall understanding"),
    }


def run_task_analysis(df, target=None, task="EDA / Exploratory", preferences=None):
    preferences = preferences or {}
    if task == "Classification":
        return classification_analysis(df, target, preferences)
    if task == "Regression":
        return regression_analysis(df, target, preferences)
    return eda_analysis(df, target, preferences)
