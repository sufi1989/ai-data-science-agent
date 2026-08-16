import pytest
from unittest.mock import patch
import json
from src.chains.micro_eda_understanding.variable_classification import variable_classification

# Test valid JSON response
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_valid_json_response(mock_invoke):
    # Define a mock response with valid JSON content
    mock_content = {
        "variables": [
            {
                "name": "air_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "continuous",
                "description": "Air temperature in Celsius."
            },
            {
                "name": "process_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "discrete",
                "description": "Process temperature in Kelvin."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': json.dumps(mock_content)})()
    mock_invoke.return_value = mock_response
    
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
    
    # Call variable_classification and check the result
    result = variable_classification(dataset_description, micro_eda)
    assert isinstance(result, dict)
    assert "variables" in result
    assert isinstance(result["variables"], list)
    for var_info in result["variables"]:
        assert "name" in var_info
        assert "role" in var_info
        assert var_info["role"] in ["feature", "target", "identifier", "auxiliary"]
        assert "type" in var_info
        assert var_info["type"] in ["numerical", "categorical"]
        if var_info["type"] == "numerical":
            assert "subtype" in var_info
            assert var_info["subtype"] in ["continuous", "discrete"]
        elif var_info["type"] == "categorical":
            assert "subtype" in var_info
            assert var_info["subtype"] in ["binary", "nominal", "ordinal"]
        assert "description" in var_info

# Test JSON response wrapped in ```json ... ```
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_markdown_json_response(mock_invoke):
    # Define a mock response with valid JSON content wrapped in ```json ... ```
    mock_content = {
        "variables": [
            {
                "name": "air_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "continuous",
                "description": "Air temperature in Celsius."
            },
            {
                "name": "process_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "discrete",
                "description": "Process temperature in Kelvin."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': f"```json\n{json.dumps(mock_content)}\n```"})()
    mock_invoke.return_value = mock_response
    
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
    
    # Call variable_classification and check the result
    result = variable_classification(dataset_description, micro_eda)
    assert isinstance(result, dict)
    assert "variables" in result
    assert isinstance(result["variables"], list)
    for var_info in result["variables"]:
        assert "name" in var_info
        assert "role" in var_info
        assert var_info["role"] in ["feature", "target", "identifier", "auxiliary"]
        assert "type" in var_info
        assert var_info["type"] in ["numerical", "categorical"]
        if var_info["type"] == "numerical":
            assert "subtype" in var_info
            assert var_info["subtype"] in ["continuous", "discrete"]
        elif var_info["type"] == "categorical":
            assert "subtype" in var_info
            assert var_info["subtype"] in ["binary", "nominal", "ordinal"]
        assert "description" in var_info

# Test invalid JSON response
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_invalid_json_response(mock_invoke):
    # Define a mock response with invalid JSON content
    mock_content = "Invalid JSON"
    mock_response = type('AIMessage', (object,), {'content': mock_content})()
    mock_invoke.return_value = mock_response
    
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
    
    # Expect ValueError to be raised for invalid JSON response
    with pytest.raises(ValueError, match="Invalid JSON response from LLM:"):
        variable_classification(dataset_description, micro_eda)

# Test missing 'variables' key in JSON response
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_missing_variables_key(mock_invoke):
    # Define a mock response with valid JSON content but missing 'variables' key
    mock_content = {
        "missing_key": [
            {
                "name": "air_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "continuous",
                "description": "Air temperature in Celsius."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': json.dumps(mock_content)})()
    mock_invoke.return_value = mock_response
    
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
    
    # Expect ValueError to be raised for missing 'variables' key
    with pytest.raises(ValueError, match="Missing 'variables' key in the response."):
        variable_classification(dataset_description, micro_eda)

# Test invalid role value
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_invalid_role(mock_invoke):
    # Define a mock response with valid JSON content but an invalid role value
    mock_content = {
        "variables": [
            {
                "name": "air_temperature",
                "role": "invalid_role",
                "type": "numerical",
                "subtype": "continuous",
                "description": "Air temperature in Celsius."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': json.dumps(mock_content)})()
    mock_invoke.return_value = mock_response
    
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
            }
        }
    }
    
    # Expect ValueError to be raised for invalid role value
    with pytest.raises(ValueError, match="'role' for variable must be one of 'feature', 'target', 'identifier', or 'auxiliary'."):
        variable_classification(dataset_description, micro_eda)

# Test invalid type value
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_invalid_type(mock_invoke):
    # Define a mock response with valid JSON content but an invalid type value
    mock_content = {
        "variables": [
            {
                "name": "air_temperature",
                "role": "feature",
                "type": "invalid_type",
                "subtype": "continuous",
                "description": "Air temperature in Celsius."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': json.dumps(mock_content)})()
    mock_invoke.return_value = mock_response
    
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
            }
        }
    }
    
    # Expect ValueError to be raised for invalid type value
    with pytest.raises(ValueError, match="'type' for variable must be either 'numerical' or 'categorical'."):
        variable_classification(dataset_description, micro_eda)

# Test invalid subtype value
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_invalid_subtype(mock_invoke):
    # Define a mock response with valid JSON content but an invalid subtype value
    mock_content = {
        "variables": [
            {
                "name": "air_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "invalid_subtype",
                "description": "Air temperature in Celsius."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': json.dumps(mock_content)})()
    mock_invoke.return_value = mock_response
    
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
            }
        }
    }
    
    # Expect ValueError to be raised for invalid subtype value
    with pytest.raises(ValueError, match="'subtype' for numerical variable must be either 'continuous' or 'discrete'."):
        variable_classification(dataset_description, micro_eda)

# Test chain invoked with correct inputs
@patch('src.chains.micro_eda_understanding.variable_classification.chain.invoke')
def test_chain_invoked_with_correct_inputs(mock_invoke):
    # Define a mock response with valid JSON content
    mock_content = {
        "variables": [
            {
                "name": "air_temperature",
                "role": "feature",
                "type": "numerical",
                "subtype": "continuous",
                "description": "Air temperature in Celsius."
            }
        ]
    }
    mock_response = type('AIMessage', (object,), {'content': json.dumps(mock_content)})()
    mock_invoke.return_value = mock_response
    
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
            }
        }
    }
    
    # Call variable_classification and check if chain.invoke() was called correctly
    result = variable_classification(dataset_description, micro_eda)
    mock_invoke.assert_called_once_with({"dataset_description": dataset_description, "micro_eda": json.dumps(micro_eda)})
