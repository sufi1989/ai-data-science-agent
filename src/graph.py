from langgraph.graph import StateGraph, START, END
from src.state import LangGraphState
from src.nodes.micro_eda_node import micro_eda_node
from src.nodes.variable_classification_node import variable_classification_node

# Create a StateGraph using LangGraphState
graph = StateGraph(LangGraphState)

# Add the existing nodes with explicit registration
graph.add_node("micro_eda_node", micro_eda_node)
graph.add_node(
    "variable_classification_node",
    variable_classification_node
)

# Connect START → micro_eda_node
graph.add_edge(START, "micro_eda_node")

# Connect micro_eda_node → variable_classification_node
graph.add_edge("micro_eda_node", "variable_classification_node")

# Connect variable_classification_node → END
graph.add_edge("variable_classification_node", END)

# Compile the graph
app = graph.compile()
