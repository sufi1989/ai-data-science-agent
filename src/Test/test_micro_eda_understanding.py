import pytest
from unittest.mock import patch
import json
from src.micro_eda_understanding import understand_data

# Mock the Ollama client chat method to simulate an empty response
@patch('ollama.client.Client.chat')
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

# Mock the Ollama client chat method to simulate an invalid JSON response
@patch('ollama.client.Client.chat')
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

# Mock the Ollama client chat method to simulate a valid JSON response
@patch('ollama.client.Client.chat')
def test_valid_json_response(mock_chat):
    # Define a mock response with valid JSON content
    mock_response = {
        "message": {
            "content": json.dumps({
                "variables": {},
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
    assert "dataset_understanding" in result
    assert "summary" in result
