import pytest
from src.state import LangGraphState
import pandas as pd

def test_valid_state():
    # Create a sample DataFrame for testing
    original_df = pd.DataFrame({
        "air_temperature": [20.5, 21.0, 22.3],
        "process_temperature": [180, 190, 200]
    })
    
    state = {
        "file_path": "data/ai4i2020.csv",
        "dataset_description": "This dataset contains information about industrial processes.",
        "original_df": original_df,
        "df": original_df.copy(),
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
        },
        "data_understanding": {}
    }
    
    assert "file_path" in state
    assert state["file_path"] == "data/ai4i2020.csv"
    
    assert "dataset_description" in state
    assert state["dataset_description"] == "This dataset contains information about industrial processes."
    
    assert "original_df" in state
    assert isinstance(state["original_df"], pd.DataFrame)
    
    assert "df" in state
    assert isinstance(state["df"], pd.DataFrame)
    
    assert "micro_eda" in state
    assert isinstance(state["micro_eda"], dict)
    assert "shape" in state["micro_eda"]
    assert "rows" in state["micro_eda"]["shape"]
    assert state["micro_eda"]["shape"]["rows"] == 3
    assert "columns" in state["micro_eda"]
    assert isinstance(state["micro_eda"]["columns"], dict)
    
    assert "data_understanding" in state
    assert isinstance(state["data_understanding"], dict)

def test_incremental_population():
    # Start with an empty state
    state: LangGraphState = {}
    
    # Populate file_path
    state["file_path"] = "data/ai4i2020.csv"
    assert "file_path" in state
    assert state["file_path"] == "data/ai4i2020.csv"
    
    # Populate dataset_description
    state["dataset_description"] = "This dataset contains information about industrial processes."
    assert "dataset_description" in state
    assert state["dataset_description"] == "This dataset contains information about industrial processes."
    
    # Create a sample DataFrame for testing
    original_df = pd.DataFrame({
        "air_temperature": [20.5, 21.0, 22.3],
        "process_temperature": [180, 190, 200]
    })
    
    # Populate original_df and df
    state["original_df"] = original_df
    assert "original_df" in state
    assert isinstance(state["original_df"], pd.DataFrame)
    
    state["df"] = original_df.copy()
    assert "df" in state
    assert isinstance(state["df"], pd.DataFrame)
    
    # Populate micro_eda
    state["micro_eda"] = {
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
    assert "micro_eda" in state
    assert isinstance(state["micro_eda"], dict)
    
    # Populate data_understanding
    state["data_understanding"] = {}
    assert "data_understanding" in state
    assert isinstance(state["data_understanding"], dict)
