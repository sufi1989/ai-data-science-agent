import pytest
from src.state import LangGraphState
from src.nodes.micro_eda_node import micro_eda_node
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

def test_micro_eda_node(temp_csv_file):
    # Initialize state with file_path
    state: LangGraphState = {
        "file_path": temp_csv_file,
        "dataset_description": "This is a temporary dataset for testing."
    }
    
    # Run the micro_eda_node
    updated_state = micro_eda_node(state)
    
    # Verify that original_df is populated
    assert "original_df" in updated_state
    assert isinstance(updated_state["original_df"], pd.DataFrame)
    
    # Verify that df is populated
    assert "df" in updated_state
    assert isinstance(updated_state["df"], pd.DataFrame)
    
    # Verify that df is a separate copy from original_df
    assert updated_state["df"] is not updated_state["original_df"]
    assert updated_state["df"].equals(updated_state["original_df"])
    
    # Verify that micro_eda is populated
    assert "micro_eda" in updated_state
    assert isinstance(updated_state["micro_eda"], dict)
    
    # Verify the structure of the Micro-EDA result
    micro_eda = updated_state["micro_eda"]
    assert "shape" in micro_eda
    assert isinstance(micro_eda["shape"], dict)
    assert "rows" in micro_eda["shape"]
    assert "columns" in micro_eda["shape"]
    
    assert "columns" in micro_eda
    assert isinstance(micro_eda["columns"], dict)
    for col in updated_state["df"].columns:
        assert col in micro_eda["columns"]
        column_info = micro_eda["columns"][col]
        assert "dtype" in column_info
        assert "unique_count" in column_info
        assert "missing_values" in column_info
        assert "origin" in column_info
        assert column_info["origin"] == "original"
    
    # Verify that no real LLM is called
    # (This test assumes that the micro_eda_node does not call any LLMs)
