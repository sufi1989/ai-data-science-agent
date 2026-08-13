import pytest
from unittest.mock import patch
from src.run_workflow import run_workflow
import pandas as pd

# Mock the understand_data function where it is used in the node
@patch('src.nodes.micro_eda_understanding_node.understand_data')
def test_real_workflow(mock_understand_data):
    # Define a mock result for understand_data
    mock_result = {
        "summary": "Mock summary",
        "insights": ["Insight 1", "Insight 2"]
    }
    mock_understand_data.return_value = mock_result
    
    # Call the run_workflow function with real dataset and description files
    final_state = run_workflow(
        "data/ai4i2020.csv",
        "data/ai4i2020_description.txt"
    )
    
    # Verify that final_state contains file_path
    assert "file_path" in final_state
    assert final_state["file_path"] == "data/ai4i2020.csv"
    
    # Verify that dataset_description exists and is non-empty
    assert "dataset_description" in final_state
    assert isinstance(final_state["dataset_description"], str)
    assert len(final_state["dataset_description"]) > 0
    
    # Verify that original_df exists and is a pandas DataFrame
    assert "original_df" in final_state
    assert isinstance(final_state["original_df"], pd.DataFrame)
    
    # Verify that df exists and is a pandas DataFrame
    assert "df" in final_state
    assert isinstance(final_state["df"], pd.DataFrame)
    
    # Verify that original_df and df are separate objects
    assert final_state["df"] is not final_state["original_df"]
    
    # Verify that original_df has 10000 rows
    assert len(final_state["original_df"]) == 10000
    
    # Verify that df has 10000 rows
    assert len(final_state["df"]) == 10000
    
    # Verify that micro_eda exists
    assert "micro_eda" in final_state
    assert isinstance(final_state["micro_eda"], dict)
    
    # Verify that micro_eda reports 10000 rows
    assert "shape" in final_state["micro_eda"]
    assert "rows" in final_state["micro_eda"]["shape"]
    assert final_state["micro_eda"]["shape"]["rows"] == 10000
    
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
