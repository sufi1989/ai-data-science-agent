import pandas as pd
from typing import Dict, Any
from src.state import LangGraphState
from src.graph import app

def run_workflow(file_path: str, description_path: str) -> Dict[str, Any]:
    # Read the dataset description from the text file
    with open(description_path, 'r') as f:
        dataset_description = f.read().strip()
    
    # Create the initial LangGraphState containing file_path and dataset_description
    initial_state: LangGraphState = {
        "file_path": file_path,
        "dataset_description": dataset_description
    }
    
    # Invoke the existing compiled graph using app.invoke(initial_state)
    final_state = app.invoke(initial_state)
    
    # Return the final state
    return final_state
