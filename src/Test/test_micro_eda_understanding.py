import pytest
from unittest.mock import patch
from src.micro_eda_understanding import understand_data

# Mock the variable_classification method to simulate a valid response
@patch('src.chains.micro_eda_understanding.variable_classification')
def test_variable_classification_called_once(mock_variable_classification):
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
    
    # Call understand_data and check if variable_classification was called once
    result = understand_data(dataset_description, micro_eda)
    mock_variable_classification.assert_called_once_with(dataset_description, micro_eda)
    
    # Expect the same valid response from understand_data
    assert result == mock_response

# Mock the variable_classification method to simulate an exception
@patch('src.chains.micro_eda_understanding.variable_classification')
def test_exception_propagation(mock_variable_classification):
    # Define a custom exception for testing
    class TestException(Exception):
        pass
    
    # Raise the custom exception in variable_classification
    mock_variable_classification.side_effect = TestException("Test Exception")
    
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
    
    # Expect the TestException to propagate through understand_data
    with pytest.raises(TestException, match="Test Exception"):
        understand_data(dataset_description, micro_eda)

# Mock the variable_classification method to simulate a valid response
@patch('src.chains.micro_eda_understanding.variable_classification')
def test_valid_response_returned(mock_variable_classification):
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
    
    # Call understand_data and check if the valid response is returned unchanged
    result = understand_data(dataset_description, micro_eda)
    assert result == mock_response
