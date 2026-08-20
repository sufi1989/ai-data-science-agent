import json
import os
from dotenv import load_dotenv
import pandas as pd
from typing import Dict, Any
from src.state import LangGraphState
from src.graph import app
import sys

# Load environment variables from .env file before invoking the graph
load_dotenv()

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

if __name__ == '__main__':
    print("Micro-EDA Workflow Runner")
    print("=" * 40)
    
    # Prompt user for dataset CSV path
    file_path = input("Enter the path to the dataset CSV file: ").strip()
    
    # Prompt user for dataset description TXT path
    description_path = input("Enter the path to the dataset description TXT file: ").strip()
    
    if not file_path or not description_path:
        print("Error: Both paths are required.")
        sys.exit(1)
    
    try:
        # Run the workflow
        final_state = run_workflow(file_path, description_path)
        
        # Display results
        print("\n" + "=" * 40)
        print("Workflow completed successfully!")
        print("=" * 40)
        
        if "data_understanding" in final_state:
            print("\nData Understanding:")
            print(json.dumps(final_state["data_understanding"], indent=2))
        
        if "micro_eda" in final_state:
            print("\nMicro-EDA Summary:")
            print(f"  Rows: {final_state['micro_eda']['shape'].get('rows', 'N/A')}")
            print(f"  Columns: {len(final_state['micro_eda']['columns'])}")
        
    except Exception as e:
        print(f"\nError running workflow: {e}")
        sys.exit(1)
