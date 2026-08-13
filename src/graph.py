from langgraph.graph import StateGraph, START, END
from src.state import LangGraphState
from src.nodes.micro_eda_node import micro_eda_node
from src.nodes.micro_eda_understanding_node import micro_eda_understanding_node

# Create a StateGraph using LangGraphState
graph = StateGraph(LangGraphState)

# Add the existing nodes
graph.add_node(micro_eda_node)
graph.add_node(micro_eda_understanding_node)

# Connect START → micro_eda
graph.connect(START, "micro_eda_node")

# Connect micro_eda → micro_eda_understanding
graph.connect("micro_eda_node", "micro_eda_understanding_node")

# Connect micro_eda_understanding → END
graph.connect("micro_eda_understanding_node", END)

# Compile the graph
app = graph.compile()
