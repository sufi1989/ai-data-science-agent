import pytest
from unittest.mock import patch
import json

# Assuming micro_eda_understanding.py is in the same directory as the test file
from src.micro_eda_understanding import understand_data

def mock_llm_response():
    return {
        "variables": {
            "air_temperature": {
                "role": "feature",
                "type": "numerical",
                "origin": "original",
                "description": "Temperature of the air"
            },
            "process_temperature": {
                "role": "feature",
                "type": "numerical",
                "origin": "original",
                "description": "Temperature during the process"
            }
        },
        "dataset_understanding": {
            "problem_type": "binary_classification",
            "target": "failure",
            "predictors": ["air_temperature", "process_temperature"],
            "categorical": [],
            "numerical": ["air_temperature", "process_temperature"],
            "identifiers": []
        },
        "summary": "This dataset contains information about machine failures with air and process temperatures."
    }

@patch('src.micro_eda_understanding.chat')
def test_valid_ollama_response(mock_chat):
    # Mock a valid JSON response
    mock_json_response = json.dumps(mock_llm_response())
    mock_message = {"message": {"content": mock_json_response}}
    mock_chat.return_value = mock_message

    # Call the function with realistic micro_eda dictionary
    dataset_description = "This is a machine failure dataset."
    micro_eda = {
        "shape": {"rows": 100, "columns": 7},
        "columns": ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear", "machine_type", "failure"],
        "dtypes": {
            "air_temperature": "float64",
            "process_temperature": "float64",
            "rotational_speed": "int64",
            "torque": "float64",
            "tool_wear": "int64",
            "machine_type": "object",
            "failure": "bool"
        },
        "unique_counts": {
            "air_temperature": 50,
            "process_temperature": 30,
            "rotational_speed": 20,
            "torque": 10,
            "tool_wear": 7,
            "machine_type": 4,
            "failure": 2
        },
        "missing_values": {
            "air_temperature": 0,
            "process_temperature": 0,
            "rotational_speed": 0,
            "torque": 0,
            "tool_wear": 0,
            "machine_type": 0,
            "failure": 0
        }
    }
    result = understand_data(dataset_description, micro_eda)

    # Assert that the result matches the expected output
    assert isinstance(result, dict)
    assert result == mock_llm_response()

@patch('src.micro_eda_understanding.chat')
def test_required_top_level_keys(mock_chat):
    # Mock a valid JSON response with missing top-level keys
    mock_json_response = json.dumps({
        "variables": {},
        "summary": ""
    })
    mock_message = {"message": {"content": mock_json_response}}
    mock_chat.return_value = mock_message

    # Call the function and expect an exception
    dataset_description = "This is a machine failure dataset."
    micro_eda = {
        "shape": {"rows": 100, "columns": 7},
        "columns": ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear", "machine_type", "failure"],
        "dtypes": {
            "air_temperature": "float64",
            "process_temperature": "float64",
            "rotational_speed": "int64",
            "torque": "float64",
            "tool_wear": "int64",
            "machine_type": "object",
            "failure": "bool"
        },
        "unique_counts": {
            "air_temperature": 50,
            "process_temperature": 30,
            "rotational_speed": 20,
            "torque": 10,
            "tool_wear": 7,
            "machine_type": 4,
            "failure": 2
        },
        "missing_values": {
            "air_temperature": 0,
            "process_temperature": 0,
            "rotational_speed": 0,
            "torque": 0,
            "tool_wear": 0,
            "machine_type": 0,
            "failure": 0
        }
    }
    with pytest.raises(ValueError):
        understand_data(dataset_description, micro_eda)

@patch('src.micro_eda_understanding.chat')
def test_invalid_json(mock_chat):
    # Mock an invalid JSON response
    mock_message = {"message": {"content": "invalid json"}}
    mock_chat.return_value = mock_message

    # Call the function and expect an exception
    dataset_description = "This is a machine failure dataset."
    micro_eda = {
        "shape": {"rows": 100, "columns": 7},
        "columns": ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear", "machine_type", "failure"],
        "dtypes": {
            "air_temperature": "float64",
            "process_temperature": "float64",
            "rotational_speed": "int64",
            "torque": "float64",
            "tool_wear": "int64",
            "machine_type": "object",
            "failure": "bool"
        },
        "unique_counts": {
            "air_temperature": 50,
            "process_temperature": 30,
            "rotational_speed": 20,
            "torque": 10,
            "tool_wear": 7,
            "machine_type": 4,
            "failure": 2
        },
        "missing_values": {
            "air_temperature": 0,
            "process_temperature": 0,
            "rotational_speed": 0,
            "torque": 0,
            "tool_wear": 0,
            "machine_type": 0,
            "failure": 0
        }
    }
    with pytest.raises(ValueError):
        understand_data(dataset_description, micro_eda)

@patch('src.micro_eda_understanding.chat')
def test_variable_schema(mock_chat):
    # Mock a valid JSON response
    mock_json_response = json.dumps(mock_llm_response())
    mock_message = {"message": {"content": mock_json_response}}
    mock_chat.return_value = mock_message

    # Call the function with realistic micro_eda dictionary
    dataset_description = "This is a machine failure dataset."
    micro_eda = {
        "shape": {"rows": 100, "columns": 7},
        "columns": ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear", "machine_type", "failure"],
        "dtypes": {
            "air_temperature": "float64",
            "process_temperature": "float64",
            "rotational_speed": "int64",
            "torque": "float64",
            "tool_wear": "int64",
            "machine_type": "object",
            "failure": "bool"
        },
        "unique_counts": {
            "air_temperature": 50,
            "process_temperature": 30,
            "rotational_speed": 20,
            "torque": 10,
            "tool_wear": 7,
            "machine_type": 4,
            "failure": 2
        },
        "missing_values": {
            "air_temperature": 0,
            "process_temperature": 0,
            "rotational_speed": 0,
            "torque": 0,
            "tool_wear": 0,
            "machine_type": 0,
            "failure": 0
        }
    }
    result = understand_data(dataset_description, micro_eda)

    # Assert that every variable contains the required fields
    for var_name, var_info in result["variables"].items():
        assert "role" in var_info
        assert "type" in var_info
        assert "origin" in var_info
        assert "description" in var_info

@patch('src.micro_eda_understanding.chat')
def test_original_variable_origin(mock_chat):
    # Mock a valid JSON response
    mock_json_response = json.dumps(mock_llm_response())
    mock_message = {"message": {"content": mock_json_response}}
    mock_chat.return_value = mock_message

    # Call the function with realistic micro_eda dictionary
    dataset_description = "This is a machine failure dataset."
    micro_eda = {
        "shape": {"rows": 100, "columns": 7},
        "columns": ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear", "machine_type", "failure"],
        "dtypes": {
            "air_temperature": "float64",
            "process_temperature": "float64",
            "rotational_speed": "int64",
            "torque": "float64",
            "tool_wear": "int64",
            "machine_type": "object",
            "failure": "bool"
        },
        "unique_counts": {
            "air_temperature": 50,
            "process_temperature": 30,
            "rotational_speed": 20,
            "torque": 10,
            "tool_wear": 7,
            "machine_type": 4,
            "failure": 2
        },
        "missing_values": {
            "air_temperature": 0,
            "process_temperature": 0,
            "rotational_speed": 0,
            "torque": 0,
            "tool_wear": 0,
            "machine_type": 0,
            "failure": 0
        }
    }
    result = understand_data(dataset_description, micro_eda)

    # Assert that every variable has origin == "original"
    for var_name, var_info in result["variables"].items():
        assert var_info["origin"] == "original"
