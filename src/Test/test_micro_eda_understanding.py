import pytest
from unittest.mock import patch, MagicMock
import json

# Assuming micro_eda_understanding.py is in the same directory as the test file
from micro_eda_understanding import understand_data

def mock_llm_response():
    return {
        "variables": {
            "age": {
                "role": "feature",
                "type": "numerical",
                "origin": "original",
                "description": "Age of the individual"
            },
            "gender": {
                "role": "feature",
                "type": "categorical",
                "origin": "original",
                "description": "Gender of the individual"
            }
        },
        "dataset_understanding": {
            "problem_type": "binary_classification",
            "target": "age",
            "predictors": ["gender"],
            "categorical": ["gender"],
            "numerical": ["age"],
            "identifiers": []
        },
        "summary": "This dataset contains information about individuals with their age and gender."
    }

@patch('micro_eda_understanding.call_ollama')
def test_valid_json_response(mock_call_ollama):
    # Mock a valid JSON response
    mock_response = json.dumps(mock_llm_response())
    mock_call_ollama.return_value = mock_response

    # Call the function with realistic micro_eda dictionary
    dataset_description = "This is a sample dataset."
    micro_eda = {
        "summary": "Sample summary",
        "variables": [
            {"name": "age", "type": "numerical"},
            {"name": "gender", "type": "categorical"}
        ]
    }
    result = understand_data(dataset_description, micro_eda)

    # Assert that the result matches the expected output
    assert isinstance(result, dict)
    assert result == mock_llm_response()

@patch('micro_eda_understanding.call_ollama')
def test_required_top_level_keys(mock_call_ollama):
    # Mock a valid JSON response with missing top-level keys
    mock_response = json.dumps({
        "variables": {},
        "summary": ""
    })
    mock_call_ollama.return_value = mock_response

    # Call the function and expect an exception
    dataset_description = "This is a sample dataset."
    micro_eda = {
        "summary": "Sample summary",
        "variables": [
            {"name": "age", "type": "numerical"},
            {"name": "gender", "type": "categorical"}
        ]
    }
    with pytest.raises(ValueError):
        understand_data(dataset_description, micro_eda)

@patch('micro_eda_understanding.call_ollama')
def test_each_variable_contains_required_fields(mock_call_ollama):
    # Mock a valid JSON response with missing fields in variables
    mock_response = json.dumps({
        "variables": {
            "age": {
                "role": "feature",
                "type": "numerical"
            }
        },
        "dataset_understanding": {},
        "summary": ""
    })
    mock_call_ollama.return_value = mock_response

    # Call the function and expect an exception
    dataset_description = "This is a sample dataset."
    micro_eda = {
        "summary": "Sample summary",
        "variables": [
            {"name": "age", "type": "numerical"},
            {"name": "gender", "type": "categorical"}
        ]
    }
    with pytest.raises(ValueError):
        understand_data(dataset_description, micro_eda)

@patch('micro_eda_understanding.call_ollama')
def test_original_variables_have_origin_original(mock_call_ollama):
    # Mock a valid JSON response with incorrect origin
    mock_response = json.dumps({
        "variables": {
            "age": {
                "role": "feature",
                "type": "numerical",
                "origin": "transformed",
                "description": "Age of the individual"
            }
        },
        "dataset_understanding": {},
        "summary": ""
    })
    mock_call_ollama.return_value = mock_response

    # Call the function and expect an exception
    dataset_description = "This is a sample dataset."
    micro_eda = {
        "summary": "Sample summary",
        "variables": [
            {"name": "age", "type": "numerical"},
            {"name": "gender", "type": "categorical"}
        ]
    }
    with pytest.raises(ValueError):
        understand_data(dataset_description, micro_eda)

@patch('micro_eda_understanding.call_ollama')
def test_invalid_json_raises_value_error(mock_call_ollama):
    # Mock an invalid JSON response
    mock_response = "invalid json"
    mock_call_ollama.return_value = mock_response

    # Call the function and expect an exception
    dataset_description = "This is a sample dataset."
    micro_eda = {
        "summary": "Sample summary",
        "variables": [
            {"name": "age", "type": "numerical"},
            {"name": "gender", "type": "categorical"}
        ]
    }
    with pytest.raises(ValueError):
        understand_data(dataset_description, micro_eda)
