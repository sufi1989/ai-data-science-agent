import pytest
from unittest.mock import patch
import json
from src.micro_eda_understanding import understand_data

# Mock the variable_classification method to simulate an empty response
@patch('src.chains.micro_eda_understanding.variable_classification')
def test_empty_response(mock_variable_classification):
    # Define a mock response with an empty content
    mock_response = {
        "variables": []
    }
    mock_variable_classification.return_value = mock_response
    
    # Sample dataset description and micro_eda
    dataset_description = "This is a temporary dataset for testing."
    micro_eda = {
        "shape": {
            "rows": 3,
            "columns": 2
        },
        "columns": {
            "air_temperature": {
                "dtype": "float64",
                "unique_count": 3,
                "missing_values": 0,
                "origin": "original"
            },
            "process_temperature": {
                "dtype": "int64",
                "unique_count": 3,
                "missing_values": 0,
                "origin": "original"
            }
        }
    }
    
    # Expect a ValueError to be raised for the empty response
    with pytest.raises(ValueError, match="Missing 'variables' key in the response."):
        understand_data(dataset_description, micro_eda)

# Mock the variable_classification method to simulate an invalid JSON response
@patch('src.chains.micro_eda_understanding.variable_classification')
def test_invalid_json_response(mock_variable_classification):
    # Define a mock response with invalid JSON content
    mock_response = {
        "variables": [
            {
                "name": "air_temperature",
                "type": "numerical",
                "subtype": "continuous",
                "role": "feature",
                "description": "Air temperature in Celsius."
            },
            {
                "name": "process_temperature",
                "type": "numerical",
                "subtype": "discrete",
                "role": "feature",
                "description": "Process temperature in Kelvin."
            }
        ]
    }
    mock_variable_classification.return_value = mock_response
    
    # Sample dataset description and micro_eda
    dataset_description = "This is a temporary dataset for testing."
    micro_eda = {
        "shape": {
            "rows": 3,
            "columns": 2
        },
        "columns": {
            "air_temperature": {
                "dtype": "float64",
                "unique_count": 3,
                "missing_values": 0,
                "origin": "original"
            },
            "process_temperature": {
                "dtype": "int64",
                "unique_count": 3,
                "missing_values": 0,
                "origin": "original"
            }
        }
    }
    
    # Expect a ValueError to be raised for the invalid JSON response
    with pytest.raises(ValueError, match="Invalid JSON response from LLM:"):
        understand_data(dataset_description, micro_eda)

# Mock the variable_classification method to simulate a valid JSON response
@patch('src.chains.micro_eda_understanding.variable_classification')
def test_valid_json_response(mock_variable_classification):
    # Define a mock response with valid JSON content
    mock_response = {
        "variables": [
            {
                "name": "air_temperature",
                "type": "numerical",
                "subtype": "continuous",
                "role": "feature",
                "description": "Air temperature in Celsius."
            },
            {
                "name": "process_temperature",
                "type": "numerical",
                "subtype": "discrete",
                "role": "feature",
                "description": "Process temperature in Kelvin."
            }
        ]
    }
    mock_variable_classification.return_value = mock_response
    
    # Sample dataset description and micro_eda
    dataset_description = "This is a temporary dataset for testing."
    micro_eda = {
        "shape": {
            "rows": 3,
            "columns": 2
        },
        "columns": {
            "air_temperature": {
                "dtype": "float64",
                "unique_count": 3,
                "missing_values": 0,
                "origin": "original"
            },
            "process_temperature": {
                "dtype": "int64",
                "unique_count": 3,
                "missing_values": 0,
                "origin": "original"
            }
        }
    }
    
    # Expect a valid response
    result = understand_data(dataset_description, micro_eda)
    assert isinstance(result, dict)
    assert "variables" in result
    assert isinstance(result["variables"], list)
    for var_info in result["variables"]:
        assert "name" in var_info
        assert "type" in var_info
        assert var_info["type"] in ["numerical", "categorical"]
        if var_info["type"] == "numerical":
            assert "subtype" in var_info
            assert var_info["subtype"] in ["continuous", "discrete"]
        elif var_info["type"] == "categorical":
            assert "subtype" in var_info
            assert var_info["subtype"] in ["binary", "nominal", "ordinal"]
        assert "role" in var_info
        assert var_info["role"] in ["feature", "target", "identifier", "auxiliary"]
        assert "description" in var_info
