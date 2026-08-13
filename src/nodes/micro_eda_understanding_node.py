from typing import Dict, Any
from src.state import LangGraphState
from src.micro_eda_understanding import understand_data

def micro_eda_understanding_node(state: LangGraphState) -> Dict[str, Any]:
    # Read dataset_description and micro_eda from state
    dataset_description = state.get("dataset_description")
    micro_eda = state.get("micro_eda")
    
    if not dataset_description:
        raise ValueError("dataset_description is missing in the state.")
    
    if not micro_eda:
        raise ValueError("micro_eda is missing in the state.")
    
    # Pass both into the existing understand_data() function
    result = understand_data(dataset_description, micro_eda)
    
    # Return only the state update: data_understanding
    return {
        "data_understanding": result
    }
