import pytest
from src.state import LangGraphState

def test_valid_state():
    state = {
        "file_path": "data/ai4i2020.csv",
        "dataset_description": "This dataset contains information about industrial processes.",
        "micro_eda": {
            "shape": {
                "rows": 10000,
                "columns": 7
            },
            "columns": {
                "air_temperature": {
                    "dtype": "float64",
                    "unique_count": 999,
                    "missing_values": 0,
                    "origin": "original"
                },
                "process_temperature": {
                    "dtype": "float64",
                    "unique_count": 500,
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
    
    assert "micro_eda" in state
    assert isinstance(state["micro_eda"], dict)
    assert "shape" in state["micro_eda"]
    assert "rows" in state["micro_eda"]["shape"]
    assert state["micro_eda"]["shape"]["rows"] == 10000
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
    
    # Populate micro_eda
    state["micro_eda"] = {
        "shape": {
            "rows": 10000,
            "columns": 7
        },
        "columns": {
            "air_temperature": {
                "dtype": "float64",
                "unique_count": 999,
                "missing_values": 0,
                "origin": "original"
            },
            "process_temperature": {
                "dtype": "float64",
                "unique_count": 500,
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
