import pytest
from src.state import LangGraphState

def test_valid_state():
    state: LangGraphState = {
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
    
    assert isinstance(state, LangGraphState)
    assert state["file_path"] == "data/ai4i2020.csv"
    assert state["dataset_description"] == "This dataset contains information about industrial processes."
    assert isinstance(state["micro_eda"], dict)
    assert isinstance(state["data_understanding"], dict)

def test_incremental_population():
    # Start with an empty state
    state: LangGraphState = {}
    
    # Populate file_path
    state["file_path"] = "data/ai4i2020.csv"
    assert isinstance(state, LangGraphState)
    assert state["file_path"] == "data/ai4i2020.csv"
    
    # Populate dataset_description
    state["dataset_description"] = "This dataset contains information about industrial processes."
    assert isinstance(state, LangGraphState)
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
    assert isinstance(state, LangGraphState)
    assert isinstance(state["micro_eda"], dict)
    
    # Populate data_understanding
    state["data_understanding"] = {}
    assert isinstance(state, LangGraphState)
    assert isinstance(state["data_understanding"], dict)
