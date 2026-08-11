import pandas as pd
import numpy as np


def profile_dataset(df: pd.DataFrame, original_df: pd.DataFrame = None):
    profile = {}

    # =====================================================
    # NO DATA MODE
    # =====================================================
    if df is None or df.empty:
        return {
            "shape": (0, 0),
            "memory_usage_mb": 0,
            "sample_rows": [],
            "columns": {
                "numeric": [],
                "categorical": [],
                "all": []
            },
            "missing_values": {},
            "summary_stats": {},
            "correlations": {},
            "data_quality": {
                "constant_columns": [],
                "high_cardinality_columns": [],
                "high_missing_columns": []
            },
            "dtype_distribution": {},
            "transformations": [],
            "plot_suggestions": [],
            "profile_brief": "Shape: (0, 0) | State: No dataset",
            "profile_context": {
                "project_aware": True,
                "data_state": "none",
                "session_ready": False
            }
        }

    # =====================================================
    # BASIC STRUCTURE
    # =====================================================
    profile["shape"] = df.shape
    profile["memory_usage_mb"] = round(
        df.memory_usage(deep=True).sum() / 1024**2, 2
    )

    profile["sample_rows"] = df.head(5).to_dict(orient="records")

    # =====================================================
    # COLUMN CLASSIFICATION
    # =====================================================
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    profile["columns"] = {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "all": list(df.columns)
    }

    # =====================================================
    # MISSING VALUES
    # =====================================================
    missing = df.isnull().sum().to_dict()
    high_missing = [k for k, v in missing.items() if v > 0]

    profile["missing_values"] = missing

    # =====================================================
    # NUMERIC SUMMARY (FACTUAL ONLY)
    # =====================================================
    if numeric_cols:
        numeric_df = df[numeric_cols]
        profile["summary_stats"] = numeric_df.describe().to_dict()

        profile["correlations"] = (
            numeric_df.corr().to_dict() if len(numeric_cols) > 1 else {}
        )
    else:
        profile["summary_stats"] = {}
        profile["correlations"] = {}

    # =====================================================
    # DATA QUALITY (DESCRIPTIVE ONLY)
    # =====================================================
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]

    high_cardinality = [
        col for col in categorical_cols
        if df[col].nunique(dropna=False) > 50
    ]

    profile["data_quality"] = {
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_cardinality,
        "high_missing_columns": high_missing
    }

    # =====================================================
    # TYPE DISTRIBUTION
    # =====================================================
    profile["dtype_distribution"] = df.dtypes.astype(str).value_counts().to_dict()

    # =====================================================
    # TRANSFORMATIONS (ONLY STRUCTURAL CHANGES)
    # =====================================================
    transformations = []

    if original_df is not None and not original_df.empty:
        try:
            transformations.append({
                "type": "shape_change",
                "row_change": df.shape[0] - original_df.shape[0],
                "col_change": df.shape[1] - original_df.shape[1]
            })

            dropped_cols = list(set(original_df.columns) - set(df.columns))
            added_cols = list(set(df.columns) - set(original_df.columns))

            if added_cols:
                transformations.append({
                    "type": "columns_added",
                    "columns": added_cols
                })

            if dropped_cols:
                transformations.append({
                    "type": "columns_removed",
                    "columns": dropped_cols
                })

        except Exception as e:
            transformations.append({
                "type": "error",
                "message": str(e)
            })

    profile["transformations"] = transformations

    # =====================================================
    # PLOT SUGGESTIONS (OPTIONAL HINTS ONLY)
    # =====================================================
    plot_suggestions = []

    if len(numeric_cols) >= 2:
        plot_suggestions.append({
            "type": "scatter",
            "columns": numeric_cols[:2]
        })

    if len(numeric_cols) >= 1 and len(categorical_cols) >= 1:
        plot_suggestions.append({
            "type": "bar",
            "columns": [categorical_cols[0], numeric_cols[0]]
        })

    if len(numeric_cols) >= 1:
        plot_suggestions.append({
            "type": "histogram",
            "columns": [numeric_cols[0]]
        })

    profile["plot_suggestions"] = plot_suggestions

    # =====================================================
    # BRIEF (LLM SAFE CONTEXT ONLY)
    # =====================================================
    profile["profile_brief"] = (
        f"Shape: {df.shape} | "
        f"Numeric: {len(numeric_cols)} | "
        f"Categorical: {len(categorical_cols)} | "
        f"Missing cols: {len(high_missing)} | "
        f"Transformations: {len(transformations)}"
    )

    return profile