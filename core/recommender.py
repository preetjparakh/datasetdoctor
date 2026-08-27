def build_recommendations(df, issues, target=None, task="None / Exploratory", preferences=None):
    recommendations = []
    seen = set()
    preferences = preferences or {}
    cleaning_mode = preferences.get("cleaning_mode", "Balanced")

    def preferred_default(safe=False):
        if cleaning_mode == "Conservative":
            return False
        if cleaning_mode == "Aggressive":
            return True
        return safe

    def add(action_id, title, severity, reason, column="", default_apply=False, params=None):
        if action_id in seen:
            return
        seen.add(action_id)
        recommendations.append(
            {
                "action_id": action_id,
                "title": title,
                "severity": severity,
                "reason": reason,
                "column": column,
                "default_apply": default_apply,
                "params": params or {},
            }
        )

    for issue in issues:
        col = issue.get("column", "")
        severity = issue["severity"]

        if issue["category"] == "Duplicates":
            add(
                "remove_duplicates",
                "Remove exact duplicate rows",
                severity,
                issue["details"],
                default_apply=preferred_default(safe=True),
            )

        elif issue["category"] == "Missing Values":
            pct = float(issue.get("metric", 0))
            if pct >= 50:
                add(
                    f"drop_high_missing_{col}",
                    "Drop column with extreme missingness",
                    severity,
                    f"{issue['details']} Keeping such a column may add more noise than signal.",
                    column=col,
                    default_apply=False,
                    params={"threshold": 50},
                )
            else:
                # Numeric -> median; categorical -> mode.
                if col in df.columns and (
                    str(df[col].dtype).startswith(("int", "float"))
                    or str(df[col].dtype).startswith("Int")
                ):
                    method = "median"
                else:
                    method = "mode"

                add(
                    f"impute_{method}_{col}",
                    f"Impute missing values using {method}",
                    severity,
                    f"{issue['details']} Phase 1 uses a simple, transparent baseline strategy.",
                    column=col,
                    default_apply=pct <= 5,
                    params={"method": method},
                )

        elif issue["category"] == "Column Quality":
            if issue["title"] == "Completely empty column":
                add(
                    f"drop_empty_{col}",
                    "Drop completely empty column",
                    severity,
                    issue["details"],
                    column=col,
                    default_apply=preferred_default(safe=True),
                )
            elif issue["title"] == "Constant column":
                add(
                    f"drop_constant_{col}",
                    "Drop constant column",
                    severity,
                    issue["details"],
                    column=col,
                    default_apply=preferred_default(safe=True),
                )
            else:
                add(
                    f"review_near_constant_{col}",
                    "Review near-constant column",
                    severity,
                    issue["details"],
                    column=col,
                    default_apply=False,
                )

        elif issue["category"] == "Feature Quality":
            add(
                f"drop_id_{col}",
                "Exclude potential identifier from training",
                severity,
                issue["details"],
                column=col,
                default_apply=False,
            )

        elif issue["category"] == "Outliers":
            add(
                f"review_outliers_{col}",
                "Review numerical outliers",
                severity,
                issue["details"]
                + " Outliers are not automatically removed because they may represent legitimate observations.",
                column=col,
                default_apply=False,
            )

        elif issue["category"] == "Categorical Consistency":
            add(
                f"normalize_category_{col}",
                "Normalize categorical text",
                severity,
                issue["details"],
                column=col,
                default_apply=preferred_default(safe=True),
            )

        elif issue["category"] == "Data Types":
            add(
                f"convert_numeric_{col}",
                "Convert numeric-looking text to numeric",
                severity,
                issue["details"],
                column=col,
                default_apply=preferred_default(safe=True),
            )

        elif issue["category"] == "ML Readiness":
            if issue["title"] == "Class imbalance detected":
                add(
                    "review_class_imbalance",
                    "Review class imbalance",
                    severity,
                    issue["details"]
                    + " Phase 1 reports the issue; it does not resample the dataset automatically.",
                    default_apply=False,
                )
            elif "leakage" in issue["title"].lower() or "post-outcome" in issue["title"].lower():
                add(
                    f"review_leakage_{col}",
                    "Review possible target leakage",
                    severity,
                    issue["details"],
                    column=col,
                    default_apply=False,
                )

        elif issue["category"] == "Dataset Structure":
            add(
                "review_small_dataset",
                "Review dataset size",
                severity,
                issue["details"],
                default_apply=False,
            )

    return recommendations
