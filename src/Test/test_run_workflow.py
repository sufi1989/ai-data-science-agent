import pytest
from unittest.mock import patch
from src.state import LangGraphState
from src.run_workflow import run_workflow
import pandas as pd

# Create a small temporary CSV for testing
@pytest.fixture
def temp_csv_file(tmp_path):
    csv_content = """air_temperature,process_temperature
20.5,180
21.0,190
22.3,200"""
    file_path = tmp_path / "temp.csv"
    with open(file_path, 'w') as f:
        f.write(csv_content)
    return str(file_path)

# Create a temporary TXT description file for testing
@pytest.fixture
def temp_description_file(tmp_path):
    description_content = "This is a temporary dataset for testing."
    file_path = tmp_path / "description.txt"
    with open(file_path, 'w') as f:
        f.write(description_content)
    return str(file_path)

# Mock the understand_data function where it is used in the node
@patch('src.nodes.micro_eda_understanding_node.understand_data')
def test_run_workflow(mock_understand_data, temp_csv_file, temp_description_file):
    # Define a mock result for understand_data
    mock_result = {"summary": "Mock summary", "insights": ["Insight 1", "Insight 2"]}
    mock_understand_data.return_value = mock_result
    
    # Run the run_workflow function
    final_state = run_workflow(temp_csv_file, temp_description_file)
    
    # Verify that the description file is read correctly
    assert "dataset_description" in final_state
    assert final_state["dataset_description"] == "This is a temporary dataset for testing."
    
    # Verify that file_path reaches the graph
    assert "file_path" in final_state
    assert final_state["file_path"] == temp_csv_file
    
    # Verify that original_df is created
    assert "original_df" in final_state
    assert isinstance(final_state["original_df"], pd.DataFrame)
    
    # Verify that df exists and is a pandas DataFrame
    assert "df" in final_state
    assert isinstance(final_state["df"], pd.DataFrame)
    
    # Verify that original_df and df are separate objects
    assert final_state["df"] is not final_state["original_df"]
    assert final_state["df"].equals(final_state["original_df"])
    
    # Verify that micro_eda exists
    assert "micro_eda" in final_state
    assert isinstance(final_state["micro_eda"], dict)
    
    # Verify that data_understanding exists
    assert "data_understanding" in final_state
    assert isinstance(final_state["data_understanding"], dict)
    
    # Verify that the final data_understanding equals the mocked result
    assert final_state["data_understanding"] == mock_result
    
    # Verify the state handoff
    mock_understand_data.assert_called_once_with(
        final_state["dataset_description"],
        final_state["micro_eda"]
    )
