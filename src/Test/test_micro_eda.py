import pytest
from unittest.mock import patch
from src.micro_eda import run_micro_eda

# This is the path to your dataset
file_path = "data/ai4i2020.csv"

def test_run_micro_eda():
    result = run_micro_eda(file_path)
    
    # Check shape
    assert isinstance(result["shape"], dict)
    assert "rows" in result["shape"]
    assert "columns" in result["shape"]
    
    # Check columns
    assert isinstance(result["columns"], dict)
    for col in result["df"].columns:
        assert col in result["columns"]
        column_info = result["columns"][col]
        assert "dtype" in column_info
        assert "unique_count" in column_info
        assert "missing_values" in column_info
        assert "origin" in column_info
        assert column_info["origin"] == "original"
    
    # Check unique counts and missing values
    for col, data in result["columns"].items():
        assert data["unique_count"] == result["df"][col].nunique()
        assert data["missing_values"] == result["df"][col].isnull().sum()

# Additional test cases can be added here to further verify the structure and correctness of the output.
