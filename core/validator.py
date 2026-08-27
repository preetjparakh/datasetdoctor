import pandas as pd


def validate_before_after(before, after):
    return {
        "rows": {
            "before": int(len(before)),
            "after": int(len(after)),
        },
        "columns": {
            "before": int(len(before.columns)),
            "after": int(len(after.columns)),
        },
        "missing_cells": {
            "before": int(before.isna().sum().sum()),
            "after": int(after.isna().sum().sum()),
        },
        "duplicate_rows": {
            "before": int(before.duplicated().sum()),
            "after": int(after.duplicated().sum()),
        },
    }
