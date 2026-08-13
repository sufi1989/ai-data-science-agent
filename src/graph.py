from langgraph.graph import StateGraph, START, END
from src.state import LangGraphState
from src.nodes.micro_eda_node import micro_eda_node
from src.nodes.micro_eda_understanding_node import micro_eda_understanding_node

# Create a StateGraph using LangGraphState
graph = StateGraph(LangGraphState)

# Add the existing nodes with explicit registration
graph.add_node("micro_eda_node", micro_eda_node)
graph.add_node(
    "micro_eda_understanding_node",
    micro_eda_understanding_node
)

# Connect START → micro_eda_node
graph.add_edge(START, "micro_eda_node")

# Connect micro_eda_node → micro_eda_understanding_node
graph.add_edge("micro_eda_node", "micro_eda_understanding_node")

# Connect micro_eda_understanding_node → END
graph.add_edge("micro_eda_understanding_node", END)

# Compile the graph
app = graph.compile()
