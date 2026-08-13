import pytest
from unittest.mock import patch
import json
from src.micro_eda_understanding import understand_data

# Mock the Ollama chat method to simulate an empty response
@patch('src.micro_eda_understanding.chat')
def test_empty_response(mock_chat):
    # Define a mock response with an empty content
    mock_response = {
        "message": {
            "content": "",
            "thinking": "LLM is processing..."
        }
    }
    mock_chat.return_value = mock_response
    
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
    with pytest.raises(ValueError, match="Empty LLM response received. Response metadata:"):
        understand_data(dataset_description, micro_eda)

# Mock the Ollama chat method to simulate an invalid JSON response
@patch('src.micro_eda_understanding.chat')
def test_invalid_json_response(mock_chat):
    # Define a mock response with invalid JSON content
    mock_response = {
        "message": {
            "content": "{invalid json}",
            "thinking": "LLM is processing..."
        }
    }
    mock_chat.return_value = mock_response
    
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

# Mock the Ollama chat method to simulate a valid JSON response
@patch('src.micro_eda_understanding.chat')
def test_valid_json_response(mock_chat):
    # Define a mock response with valid JSON content
    mock_response = {
        "message": {
            "content": json.dumps({
                "variables": {
                    "air_temperature": {
                        "variable_type": {
                            "category": "numerical",
                            "subtype": "continuous",
                            "binary": False
                        },
                        "role": "feature",
                        "summary": "This is the air temperature variable."
                    },
                    "process_temperature": {
                        "variable_type": {
                            "category": "numerical",
                            "subtype": "discrete",
                            "binary": False
                        },
                        "role": "feature",
                        "summary": "This is the process temperature variable."
                    }
                },
                "dataset_understanding": "This is a dataset understanding.",
                "summary": "This is a summary."
            }),
            "thinking": "LLM is processing..."
        }
    }
    mock_chat.return_value = mock_response
    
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
    for var_name, var_info in result["variables"].items():
        assert "variable_type" in var_info
        assert isinstance(var_info["variable_type"], dict)
        assert "category" in var_info["variable_type"]
        assert var_info["variable_type"]["category"] in ["numerical", "categorical"]
        if var_info["variable_type"]["category"] == "numerical":
            assert "subtype" in var_info["variable_type"]
            assert var_info["variable_type"]["subtype"] in ["continuous", "discrete"]
        elif var_info["variable_type"]["category"] == "categorical":
            assert "subtype" in var_info["variable_type"]
            assert var_info["variable_type"]["subtype"] in ["nominal", "ordinal"]
        assert "binary" in var_info["variable_type"]
        assert isinstance(var_info["variable_type"]["binary"], bool)
        assert "role" in var_info
        assert isinstance(var_info["role"], str)
        assert "summary" in var_info
        assert isinstance(var_info["summary"], str)
    assert "dataset_understanding" in result
    assert isinstance(result["dataset_understanding"], str)
    assert "summary" in result
    assert isinstance(result["summary"], str)
