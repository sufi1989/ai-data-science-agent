from typing import Dict, Any
from src.chains.micro_eda_understanding.variable_classification import variable_classification

def understand_data(dataset_description: str, micro_eda: dict) -> dict:
    # Delegate to the new variable_classification LangChain implementation
    return variable_classification(dataset_description, micro_eda)
