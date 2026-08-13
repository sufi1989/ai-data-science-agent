from typing import Dict
from src.state import LangGraphState
from src.micro_eda import load_dataset, generate_micro_eda

def micro_eda_node(state: LangGraphState) -> Dict[str, any]:
    # Read file_path from state
    file_path = state.get("file_path")
    
    if not file_path:
        raise ValueError("file_path is missing in the state.")
    
    # Load the dataset using existing Micro-EDA loading functionality
    original_df = load_dataset(file_path)
    
    # Store the loaded DataFrame as state["original_df"]
    state["original_df"] = original_df
    
    # Create a working copy using original_df.copy() and store it as state["df"]
    df = original_df.copy()
    state["df"] = df
    
    # Run the existing deterministic Micro-EDA functionality
    micro_eda_result = generate_micro_eda(df)
    
    # Store the Micro-EDA result in state["micro_eda"]
    state["micro_eda"] = micro_eda_result
    
    # Return only the state fields that this node updates
    return {
        "original_df": original_df,
        "df": df,
        "micro_eda": micro_eda_result
    }
