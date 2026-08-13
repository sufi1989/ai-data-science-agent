import pandas as pd
from typing import Dict, Any

def load_dataset(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)

def generate_micro_eda(df: pd.DataFrame) -> Dict[str, Any]:
    profile = {
        "shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1])
        },
        "columns": {}
    }
    
    for col in df.columns:
        column_info = {
            "dtype": str(df[col].dtype),
            "unique_count": int(df[col].nunique()),
            "missing_values": int(df[col].isnull().sum()),
            "origin": "original"
        }
        profile["columns"][col] = column_info
    
    return profile

def run_micro_eda(file_path: str) -> Dict[str, Any]:
    df = load_dataset(file_path)
    result = generate_micro_eda(df)
    # Do not add the DataFrame to the result
    return result
