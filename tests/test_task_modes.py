
import pandas as pd
from core.task_analysis import run_task_analysis


def test_classification_mode():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 6],
        "target": [0, 0, 0, 0, 0, 1],
    })
    result = run_task_analysis(
        df, "target", "Classification",
        {"priority": "F1 score"}
    )
    assert result["class_distribution"]
    assert any(x["label"] == "Classes" for x in result["summary"])


def test_regression_mode():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 6],
        "target": [10, 12, 13, 18, 25, 30],
    })
    result = run_task_analysis(
        df, "target", "Regression",
        {"priority": "Minimize MAE"}
    )
    assert result["target_distribution"]
    assert any(x["label"] == "Target skewness" for x in result["summary"])


def test_eda_mode():
    df = pd.DataFrame({
        "x": [1, 2, 3],
        "category": ["A", "B", "A"],
    })
    result = run_task_analysis(
        df, None, "EDA / Exploratory",
        {"priority": "Data quality"}
    )
    assert any(x["label"] == "Dataset size" for x in result["summary"])
