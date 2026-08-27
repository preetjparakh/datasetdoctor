import pandas as pd


def _find_action(actions, action_id):
    for action in actions:
        if action["action_id"] == action_id:
            return action
    return None


def apply_actions(df, actions, target=None):
    log = []

    # 1. Duplicates
    action = _find_action(actions, "remove_duplicates")
    if action:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)
        log.append(
            {
                "Action": "Remove exact duplicates",
                "Column": "",
                "Result": f"Removed {removed:,} rows.",
            }
        )

    # 2. Column actions
    for action in actions:
        aid = action["action_id"]
        col = action.get("column")

        if not col or col not in df.columns:
            continue

        if aid.startswith("drop_empty_") or aid.startswith("drop_constant_") or aid.startswith("drop_high_missing_"):
            df = df.drop(columns=[col])
            log.append(
                {
                    "Action": action["title"],
                    "Column": col,
                    "Result": "Column removed.",
                }
            )

        elif aid.startswith("drop_id_"):
            df = df.drop(columns=[col])
            log.append(
                {
                    "Action": action["title"],
                    "Column": col,
                    "Result": "Column excluded from cleaned dataset.",
                }
            )

        elif aid.startswith("impute_median_"):
            median = df[col].median()
            missing_before = int(df[col].isna().sum())
            df[col] = df[col].fillna(median)
            log.append(
                {
                    "Action": "Median imputation",
                    "Column": col,
                    "Result": f"Filled {missing_before:,} values with median {median}.",
                }
            )

        elif aid.startswith("impute_mode_"):
            mode = df[col].mode(dropna=True)
            if len(mode) > 0:
                fill_value = mode.iloc[0]
                missing_before = int(df[col].isna().sum())
                df[col] = df[col].fillna(fill_value)
                log.append(
                    {
                        "Action": "Mode imputation",
                        "Column": col,
                        "Result": f"Filled {missing_before:,} values with mode '{fill_value}'.",
                    }
                )

        elif aid.startswith("normalize_category_"):
            non_null = df[col].notna()
            df.loc[non_null, col] = (
                df.loc[non_null, col]
                .astype(str)
                .str.strip()
            )

            # Case normalization is intentionally conservative:
            # only collapse values that differ solely by case/whitespace.
            mapping = {}
            for value in df.loc[non_null, col].unique():
                key = str(value).casefold()
                mapping.setdefault(key, value)

            df.loc[non_null, col] = df.loc[non_null, col].map(
                lambda x: mapping.get(str(x).casefold(), x)
            )

            log.append(
                {
                    "Action": "Normalize categorical text",
                    "Column": col,
                    "Result": "Trimmed whitespace and unified case-only variants.",
                }
            )

        elif aid.startswith("convert_numeric_"):
            before_dtype = str(df[col].dtype)
            converted = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            )
            valid_ratio = converted.notna().mean()

            if valid_ratio >= 0.90:
                df[col] = converted
                log.append(
                    {
                        "Action": "Convert numeric-looking text",
                        "Column": col,
                        "Result": f"Converted column from {before_dtype} to numeric.",
                    }
                )

    return df, log
