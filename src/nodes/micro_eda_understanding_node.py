from typing import Dict, Any
from src.state import LangGraphState
from src.chains.micro_eda_understanding.variable_classification import variable_classification

def micro_eda_understanding_node(state: LangGraphState) -> Dict[str, Any]:
    # Read dataset_description and micro_eda from state
    dataset_description = state.get("dataset_description")
    micro_eda = state.get("micro_eda")
    
    if not dataset_description:
        raise ValueError("dataset_description is missing in the state.")
    
    if not micro_eda:
        raise ValueError("micro_eda is missing in the state.")
    
    # Call variable_classification directly
    result = variable_classification(dataset_description, micro_eda)
    
    # Return only the state update: data_understanding
    return {
        "data_understanding": result
    }
