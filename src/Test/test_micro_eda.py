import pytest
from unittest.mock import patch
from src.micro_eda import run_micro_eda, load_dataset

# This is the path to your dataset
file_path = "data/ai4i2020.csv"

def test_run_micro_eda():
    result = run_micro_eda(file_path)
    
    # Check shape
    assert isinstance(result["shape"], dict)
    assert "rows" in result["shape"]
    assert "columns" in result["shape"]
    assert isinstance(result["shape"]["rows"], int)
    assert isinstance(result["shape"]["columns"], int)
    
    # Check columns
    assert isinstance(result["columns"], dict)
    for col, column_info in result["columns"].items():
        assert "dtype" in column_info
        assert "unique_count" in column_info
        assert "missing_values" in column_info
        assert "origin" in column_info
        assert isinstance(column_info["unique_count"], int)
        assert isinstance(column_info["missing_values"], int)
        assert column_info["origin"] == "original"
    
    # Load the actual dataset to validate unique counts and missing values
    df = load_dataset(file_path)
    
    # Check unique counts and missing values against the actual dataset
    for col, data in result["columns"].items():
        assert data["unique_count"] == df[col].nunique()
        assert data["missing_values"] == df[col].isnull().sum()

def test_micro_eda_json_serializable():
    import json
    result = run_micro_eda(file_path)
    
    # Verify that the Micro-EDA result can be passed to json.dumps()
    try:
        json.dumps(result)
    except (TypeError, OverflowError) as e:
        pytest.fail(f"Micro-EDA result is not JSON serializable: {e}")
