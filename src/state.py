from typing import TypedDict

class LangGraphState(TypedDict, total=False):
    """
    Initial schema for the LangGraph state in the current data-science workflow.
    
    Attributes:
        file_path (str): The location of the dataset.
        dataset_description (str): User-provided contextual/domain information about the dataset.
        micro_eda (dict): Factual deterministic output produced by micro_eda.py.
        data_understanding (dict): Structured interpretation produced by micro_eda_understanding.py.
    """
    file_path: str
    dataset_description: str
    micro_eda: dict
    data_understanding: dict
