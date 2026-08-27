def calculate_health_score(df, issues, target=None, task="None / Exploratory"):
    # Transparent Phase-1 scoring.
    # Start from 100 and apply bounded penalties.
    score = 100.0

    penalties = {
        "Missing Values": 0.0,
        "Duplicates": 0.0,
        "Column Quality": 0.0,
        "Feature Quality": 0.0,
        "Outliers": 0.0,
        "Categorical Consistency": 0.0,
        "Data Types": 0.0,
        "ML Readiness": 0.0,
        "Dataset Structure": 0.0,
    }

    severity_penalty = {
        "Critical": 15,
        "High": 10,
        "Medium": 5,
        "Low": 2,
        "Info": 0,
    }

    for issue in issues:
        category = issue["category"]
        penalties[category] = penalties.get(category, 0) + severity_penalty.get(
            issue["severity"], 0
        )

    # Cap category penalties so one category cannot destroy the entire score.
    caps = {
        "Missing Values": 20,
        "Duplicates": 15,
        "Column Quality": 15,
        "Feature Quality": 10,
        "Outliers": 10,
        "Categorical Consistency": 10,
        "Data Types": 10,
        "ML Readiness": 25,
        "Dataset Structure": 10,
    }

    applied = {}
    for category, penalty in penalties.items():
        applied[category] = min(penalty, caps.get(category, 10))
        score -= applied[category]

    score = max(0, min(100, round(score)))

    components = {}
    for category, cap in caps.items():
        components[category] = max(0, cap - applied.get(category, 0))

    return {
        "overall": score,
        "components": components,
        "penalties": applied,
    }
