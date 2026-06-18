from langgraph.graph import StateGraph, END

from src.state import State
from src.graph import planner_node, coder_node, reviewer_node
from src.executor import executor_node

import pandas as pd

workflow = StateGraph(State)

workflow.add_node("planner", planner_node)
workflow.add_node("coder", coder_node)
workflow.add_node("executor", executor_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "coder")
workflow.add_edge("coder", "executor")
workflow.add_edge("executor", "reviewer")

def route(state):
    if state.get("approved"):
        return END
    if state.get("attempts", 0) >= 2:
        return END
    return "coder"

workflow.add_conditional_edges("reviewer", route)

app = workflow.compile()

df = pd.read_csv(r"D:\AI_DataScientist\data\ai4i2020.csv")

result = app.invoke({
    "user_request": "Perform exploratory data analysis on this dataset. Find patterns, missing values, correlations, and anomalies.",
    "df": df,
    "attempts": 0
})

print(result)