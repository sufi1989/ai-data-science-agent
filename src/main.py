from langgraph.graph import StateGraph, END
from src.graph import planner_node, coder_node, reviewer_node
from src.executor import executor_node
from src.state import State
import pandas as pd


# -------------------
# GRAPH
# -------------------
workflow = StateGraph(State)

workflow.add_node("planner", planner_node)
workflow.add_node("coder", coder_node)
workflow.add_node("executor", executor_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "coder")
workflow.add_edge("coder", "executor")
workflow.add_edge("executor", "reviewer")


# -------------------
# ROUTING LOGIC
# -------------------
def route_after_review(state):
    if state.get("approved"):
        return END

    if state.get("attempts", 0) >= 3:
        return END

    return "coder"


workflow.add_conditional_edges(
    "reviewer",
    route_after_review
)

app = workflow.compile()


# -------------------
# LOAD DATA
# -------------------
df = pd.read_csv(r"D:\AI_DataScientist\data\ai4i2020.csv")


# -------------------
# INITIAL STATE
# -------------------
initial_state = {
    "user_request": "Perform exploratory data analysis on the dataset and identify key insights, correlations, and anomalies.",
    "df": df,
    "attempts": 0
}


# -------------------
# RUN
# -------------------
result = app.invoke(initial_state)

print(result)