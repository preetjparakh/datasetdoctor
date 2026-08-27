import numpy as np
import pandas as pd


def _safe_number(value):
    """
    Convert numpy numeric values into normal Python numbers
    so they can safely be displayed/exported.
    """
    if pd.isna(value):
        return None

    if isinstance(value, (np.integer, np.floating)):
        return float(value)

    return value


def profile_dataset(
    df,
    target=None,
    task="EDA / Exploratory",
    detected_encoding=None,
    detected_separator=None,
):
    """
    Generate a complete dataset profile.

    This function intentionally contains descriptive statistics only.
    Detection and recommendations are handled separately.
    """

    columns_info = {}

    for col in df.columns:

        series = df[col]

        row_count = len(series)

        missing_count = int(
            series.isna().sum()
        )

        unique_count = int(
            series.nunique(
                dropna=True
            )
        )

        missing_pct = (
            missing_count / row_count * 100
            if row_count > 0
            else 0
        )

        unique_pct = (
            unique_count / row_count * 100
            if row_count > 0
            else 0
        )

        info = {
            "dtype": str(series.dtype),

            "count": int(row_count),

            "missing_count": missing_count,

            "missing_pct": float(
                missing_pct
            ),

            "unique_count": unique_count,

            "unique_pct": float(
                unique_pct
            ),
        }

        # -----------------------------
        # Numerical statistics
        # -----------------------------

        if pd.api.types.is_numeric_dtype(series):

            info["mean"] = _safe_number(
                series.mean()
            )

            info["median"] = _safe_number(
                series.median()
            )

            info["std"] = _safe_number(
                series.std()
            )

            info["min"] = _safe_number(
                series.min()
            )

            info["max"] = _safe_number(
                series.max()
            )

            info["skewness"] = _safe_number(
                series.skew()
            )

        else:

            info["mean"] = None
            info["median"] = None
            info["std"] = None
            info["min"] = None
            info["max"] = None
            info["skewness"] = None

        columns_info[str(col)] = info

    # -----------------------------
    # Dataset-level statistics
    # -----------------------------

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    categorical_columns = df.select_dtypes(
        include=[
            "object",
            "string",
            "category",
        ]
    ).columns

    datetime_columns = df.select_dtypes(
        include=[
            "datetime",
            "datetimetz",
        ]
    ).columns

    memory_mb = (
        df.memory_usage(
            deep=True
        ).sum()
        / (1024 ** 2)
    )

    return {

        # Basic dimensions
        "rows": int(len(df)),

        "columns": int(
            len(df.columns)
        ),

        # Quality statistics
        "duplicate_rows": int(
            df.duplicated().sum()
        ),

        "missing_cells": int(
            df.isna().sum().sum()
        ),

        # Resource information
        "memory_mb": round(
            float(memory_mb),
            3
        ),

        # Column-type information
        "numeric_columns": int(
            len(numeric_columns)
        ),

        "categorical_columns": int(
            len(categorical_columns)
        ),

        "datetime_columns": int(
            len(datetime_columns)
        ),

        # Task information
        "target": target,

        "task": task,

        # File diagnostics
        "detected_encoding": (
            detected_encoding
        ),

        "detected_separator": (
            detected_separator
        ),

        # Detailed column profile
        "columns_info": columns_info,
    }