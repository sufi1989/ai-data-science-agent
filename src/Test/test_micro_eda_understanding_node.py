import pytest
from unittest.mock import patch
from src.state import LangGraphState
from src.nodes.micro_eda_understanding_node import micro_eda_understanding_node

# Mock the understand_data function where it is used in the node
@patch('src.nodes.micro_eda_understanding_node.understand_data')
def test_micro_eda_understanding_node(mock_understand_data):
    # Create a sample state for testing
    state: LangGraphState = {
        "dataset_description": "This is a temporary dataset for testing.",
        "micro_eda": {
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
    }
    
    # Define a mock result for understand_data
    mock_result = {"summary": "Mock summary", "insights": ["Insight 1", "Insight 2"]}
    mock_understand_data.return_value = mock_result
    
    # Run the micro_eda_understanding_node
    updated_state = micro_eda_understanding_node(state)
    
    # Verify that dataset_description is read from state
    assert "dataset_description" in state
    assert state["dataset_description"] == "This is a temporary dataset for testing."
    
    # Verify that micro_eda is read from state
    assert "micro_eda" in state
    
    # Verify that understand_data() is called with both values
    mock_understand_data.assert_called_once_with(state["dataset_description"], state["micro_eda"])
    
    # Verify that data_understanding is returned
    assert "data_understanding" in updated_state
    assert updated_state["data_understanding"] == mock_result
    
    # Verify the structure of the result
    assert isinstance(updated_state["data_understanding"], dict)
    assert "summary" in updated_state["data_understanding"]
    assert "insights" in updated_state["data_understanding"]
    assert isinstance(updated_state["data_understanding"]["insights"], list)

def test_missing_dataset_description():
    # Create a sample state without dataset_description
    state: LangGraphState = {
        "micro_eda": {}
    }
    
    with pytest.raises(ValueError, match="dataset_description is missing in the state."):
        micro_eda_understanding_node(state)

def test_missing_micro_eda():
    # Create a sample state without micro_eda
    state: LangGraphState = {
        "dataset_description": "This is a temporary dataset for testing."
    }
    
    with pytest.raises(ValueError, match="micro_eda is missing in the state."):
        micro_eda_understanding_node(state)
