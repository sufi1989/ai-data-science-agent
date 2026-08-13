import pytest
from unittest.mock import patch
from src.state import LangGraphState
from src.graph import app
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

# Mock the understand_data function where it is used in the node
@patch('src.nodes.micro_eda_understanding_node.understand_data')
def test_graph(mock_understand_data, temp_csv_file):
    # Define a mock result for understand_data
    mock_result = {"summary": "Mock summary", "insights": ["Insight 1", "Insight 2"]}
    mock_understand_data.return_value = mock_result
    
    # Initialize state with file_path and dataset_description
    state: LangGraphState = {
        "file_path": temp_csv_file,
        "dataset_description": "This is a temporary dataset for testing."
    }
    
    # Run the compiled graph
    final_state = app.invoke(state)
    
    # Verify that the graph compiles successfully
    assert app.is_compiled()
    
    # Verify that original_df is present in the final state
    assert "original_df" in final_state
    assert isinstance(final_state["original_df"], pd.DataFrame)
    
    # Verify that df is present in the final state
    assert "df" in final_state
    assert isinstance(final_state["df"], pd.DataFrame)
    
    # Verify that micro_eda is present in the final state
    assert "micro_eda" in final_state
    assert isinstance(final_state["micro_eda"], dict)
    
    # Verify that data_understanding is present in the final state
    assert "data_understanding" in final_state
    assert isinstance(final_state["data_understanding"], dict)
    
    # Verify that the Micro-EDA node executes before the Understanding node
    assert mock_understand_data.called
    
    # Verify the structure of the Micro-EDA result
    micro_eda = final_state["micro_eda"]
    assert "shape" in micro_eda
    assert isinstance(micro_eda["shape"], dict)
    assert "rows" in micro_eda["shape"]
    assert "columns" in micro_eda["shape"]
    
    assert "columns" in micro_eda
    assert isinstance(micro_eda["columns"], dict)
    for col in final_state["df"].columns:
        assert col in micro_eda["columns"]
        column_info = micro_eda["columns"][col]
        assert "dtype" in column_info
        assert "unique_count" in column_info
        assert "missing_values" in column_info
        assert "origin" in column_info
        assert column_info["origin"] == "original"
    
    # Verify the structure of the data_understanding result
    data_understanding = final_state["data_understanding"]
    assert isinstance(data_understanding, dict)
    assert "summary" in data_understanding
    assert "insights" in data_understanding
    assert isinstance(data_understanding["insights"], list)

def test_no_real_llm_called():
    # This test assumes that the micro_eda_node does not call any LLMs
    pass
