from langgraph.graph import StateGraph, END

from src.state import State
from src.executor import executor_node

from src.llm import (
    call_deepseek,
    call_qwen_coder,
    call_qwen_reviewer,
    call_gemma
)

import re


# -------------------
# PROFILER NODE
# -------------------
def profiler_node(state):
    df = state.get("df", None)

    # -------------------------
    # CASE 1: NO DATASET
    # -------------------------
    if df is None:
        return {
            **state,
            "profile": {
                "has_dataset": False,
                "message": "No dataset provided"
            },
            "profile_summary": """
No dataset was provided.

This is a pure text request, so:
- No profiling performed
- No SQL mode available
- Only Python reasoning / LLM reasoning will be used
"""
        }

    # -------------------------
    # CASE 2: EMPTY DATASET
    # -------------------------
    if df.empty:
        return {
            **state,
            "profile": {
                "has_dataset": True,
                "shape": (0, 0),
                "message": "Empty dataset"
            },
            "profile_summary": "Dataset is empty. Cannot perform meaningful analysis."
        }

    # -------------------------
    # NORMAL PROFILING
    # -------------------------
    profile = {
        "has_dataset": True,
        "shape": df.shape,
        "columns": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing": df.isnull().sum().to_dict(),
        "numeric_summary": df.select_dtypes(include=["number"]).describe().to_dict()
    }

    summary_prompt = f"""
Summarize this dataset for a data scientist:

{profile}
"""

    profile_summary = call_deepseek(summary_prompt)

    return {
        **state,
        "profile": profile,
        "profile_summary": profile_summary
    }


# -------------------
# PLANNER NODE
# -------------------
def planner_node(state):
    prompt = f"""
USER REQUEST:
{state["user_request"]}

DATASET PROFILE:
{state.get("profile_summary", "")}

Decide best approach:
- python
- sql
- hybrid

End with:
MODE: python | sql | hybrid
"""

    output = call_deepseek(prompt)

    match = re.search(r"mode\s*:\s*(python|sql|hybrid)", output, re.IGNORECASE)
    mode = match.group(1).lower() if match else "python"

    return {
        **state,
        "plan": output,
        "mode": mode
    }


# -------------------
# CODER NODE
# -------------------
def coder_node(state):
    prompt = f"""
USER REQUEST:
{state["user_request"]}

PLAN:
{state["plan"]}

DATA PROFILE:
{state.get("profile_summary", "")}

MODE:
{state.get("mode")}

Write ONLY executable code.
"""

    code = call_qwen_coder(prompt)

    return {
        **state,
        "code": code,
        "final_code": None
    }


# -------------------
# REVIEWER NODE
# -------------------
def reviewer_node(state):
    prompt = f"""
USER REQUEST:
{state["user_request"]}

CODE:
{state.get("final_code")}

RESULT:
{state.get("execution_result")}

Return only:
APPROVED or REJECTED
"""

    review = call_qwen_reviewer(prompt).strip().upper()

    return {
        **state,
        "review": review,
        "approved": review == "APPROVED",
        "attempts": state.get("attempts", 0) + 1
    }


# -------------------
# GEMMA WRITER NODE
# -------------------
def gemma_writer_node(state):
    prompt = f"""
Write a professional data science report.

USER REQUEST:
{state["user_request"]}

PLAN:
{state["plan"]}

RESULT:
{state.get("execution_result")}

Write in clean markdown. No code.
"""

    report = call_gemma(prompt)

    return {
        **state,
        "report": report
    }


# -------------------
# ROUTING LOGIC
# -------------------
def route_after_review(state):
    if state.get("approved"):
        return "gemma"

    if state.get("attempts", 0) >= 3:
        return "gemma"

    return "coder"


# -------------------
# BUILD GRAPH
# -------------------
workflow = StateGraph(State)

workflow.add_node("profiler", profiler_node)
workflow.add_node("planner", planner_node)
workflow.add_node("coder", coder_node)
workflow.add_node("executor", executor_node)
workflow.add_node("reviewer", reviewer_node)
workflow.add_node("gemma", gemma_writer_node)

workflow.set_entry_point("profiler")

workflow.add_edge("profiler", "planner")
workflow.add_edge("planner", "coder")
workflow.add_edge("coder", "executor")
workflow.add_edge("executor", "reviewer")

workflow.add_conditional_edges(
    "reviewer",
    route_after_review,
    {
        "coder": "coder",
        "gemma": "gemma"
    }
)

workflow.add_edge("gemma", END)

app = workflow.compile()