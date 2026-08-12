import pandas as pd
from typing import Dict, Any

def load_dataset(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)

def generate_micro_eda(df: pd.DataFrame) -> Dict[str, Any]:
    profile = {
        "shape": {
            "rows": df.shape[0],
            "columns": df.shape[1]
        },
        "columns": {}
    }
    
    for col in df.columns:
        profile["columns"][col] = {
            "dtype": str(df[col].dtype),
            "unique_count": df[col].nunique(),
            "missing_values": df[col].isnull().sum(),
            "origin": "original"
        }
    
    return profile

def run_micro_eda(file_path: str) -> Dict[str, Any]:
    df = load_dataset(file_path)
    result = generate_micro_eda(df)
    result["df"] = df
    return result
