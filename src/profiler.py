import pandas as pd
import numpy as np


def profile_dataset(df: pd.DataFrame):
    profile = {}

    # -------------------------
    # NO DATA MODE (IMPORTANT FIX)
    # -------------------------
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
            "insights": [
                "No dataset provided. This is a pure reasoning / coding task."
            ],
            "summary_text": """
DATASET PROFILE

No dataset provided.
System is operating in text-only reasoning mode.
"""
        }

    # -------------------------
    # BASIC STRUCTURE
    # -------------------------
    profile["shape"] = df.shape
    profile["memory_usage_mb"] = round(df.memory_usage(deep=True).sum() / 1024**2, 2)

    # -------------------------
    # SAMPLE DATA
    # -------------------------
    profile["sample_rows"] = df.head(5).to_dict(orient="records")

    # -------------------------
    # COLUMN CLASSIFICATION
    # -------------------------
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    profile["columns"] = {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "all": list(df.columns)
    }

    # -------------------------
    # MISSING VALUES
    # -------------------------
    missing = df.isnull().sum().to_dict()
    profile["missing_values"] = missing

    high_missing = [k for k, v in missing.items() if v > 0]

    # -------------------------
    # NUMERIC SUMMARY
    # -------------------------
    numeric_df = df[numeric_cols]

    if len(numeric_cols) > 0:
        profile["summary_stats"] = numeric_df.describe().to_dict()
        profile["correlations"] = numeric_df.corr().to_dict() if len(numeric_cols) > 1 else {}
    else:
        profile["summary_stats"] = {}
        profile["correlations"] = {}

    # -------------------------
    # DATA QUALITY SIGNALS
    # -------------------------
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]

    high_cardinality = [
        col for col in categorical_cols
        if df[col].nunique() > 50
    ]

    profile["data_quality"] = {
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_cardinality,
        "high_missing_columns": high_missing
    }

    # -------------------------
    # DATA TYPE INSIGHTS
    # -------------------------
    dtype_summary = df.dtypes.astype(str).value_counts().to_dict()
    profile["dtype_distribution"] = dtype_summary

    # -------------------------
    # INSIGHTS
    # -------------------------
    insights = []

    if numeric_cols:
        insights.append(
            f"{len(numeric_cols)} numeric columns → good for regression, clustering, correlation analysis."
        )

    if categorical_cols:
        insights.append(
            f"{len(categorical_cols)} categorical columns → good for classification or grouping tasks."
        )

    if high_missing:
        insights.append(
            f"Missing values detected in {len(high_missing)} columns → requires imputation or cleaning."
        )

    if constant_cols:
        insights.append(
            f"Constant columns detected (low variance): {constant_cols}"
        )

    if high_cardinality:
        insights.append(
            f"High-cardinality categorical columns: {high_cardinality} (may need encoding strategy)"
        )

    profile["insights"] = insights

    # -------------------------
    # FINAL LLM SUMMARY
    # -------------------------
    profile["summary_text"] = f"""
DATASET PROFILE

Shape:
- {df.shape}

Memory Usage:
- {profile['memory_usage_mb']} MB

Columns:
- Numeric: {len(numeric_cols)}
- Categorical: {len(categorical_cols)}
- Total: {len(df.columns)}

Missing Data:
- Columns with missing values: {len(high_missing)}

Data Quality Issues:
- Constant columns: {len(constant_cols)}
- High cardinality columns: {len(high_cardinality)}

Key Insights:
{chr(10).join(insights)}

Sample Rows:
{profile['sample_rows']}
"""

    return profile