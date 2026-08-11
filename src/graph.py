from langgraph.graph import StateGraph, END

from src.state import State
from src.executor import executor_node

from src.llm import (
    call_deepseek,
    call_qwen_coder,
    call_qwen_reviewer,
    call_gemma
)


# =========================================================
# INIT STATE SAFETY
# =========================================================
def init_state(state):
    state.setdefault("execution_logs", [])
    state.setdefault("artifacts", {})
    state.setdefault("attempts", 0)
    state.setdefault("transformations", [])
    state.setdefault("step_history", [])
    state.setdefault("plot_config", {"save": False})
    return state


# =========================================================
# STEP LOGGER
# =========================================================
def log_step(state, step_name, content):
    state["step_history"].append({
        "step": step_name,
        "content": content
    })
    return state


# =========================================================
# PROFILER NODE (FACTUAL ONLY)
# =========================================================
def profiler_node(state):
    state = init_state(state)

    df = state.get("df")

    if df is None:
        state = log_step(state, "profiler", "No dataset provided")
        return {
            **state,
            "profile": {"has_dataset": False},
            "profile_summary": "No dataset provided"
        }

    if df.empty:
        state = log_step(state, "profiler", "Empty dataset")
        return {
            **state,
            "profile": {"has_dataset": True, "empty": True},
            "profile_summary": "Dataset is empty"
        }

    profile = {
        "shape": df.shape,
        "columns": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing": df.isnull().sum().to_dict(),
        "numeric_summary": df.select_dtypes(include=["number"]).describe().to_dict()
    }

    profile_summary = call_deepseek(
        f"Describe variables and basic stats ONLY. No inference.\n{profile}"
    )

    state = log_step(state, "profiler", profile_summary)

    return {
        **state,
        "profile": profile,
        "profile_summary": profile_summary
    }


# =========================================================
# PLANNER NODE (FULLY USER-GUIDED, NO EXPANSION)
# =========================================================
def planner_node(state):
    state = init_state(state)

    prompt = f"""
USER REQUEST:
{state.get("user_request")}

DATA PROFILE:
{state.get("profile_summary", "")}

RULES:
- Do NOT expand scope
- Do NOT add ML, predictions, or feature engineering
- Do NOT assume missing steps
- Only translate request into steps needed to execute it exactly

Return:

PLAN:
(step-by-step execution of ONLY what user asked)

PLOT_REQUIRED:
YES or NO

PLOT_SUGGESTION:
(optional)
"""

    output = call_deepseek(prompt)

    state = log_step(state, "planner", output)

    plot_required = "PLOT_REQUIRED: YES" in output.upper()

    state["plot_config"] = {"save": plot_required}

    return {
        **state,
        "plan": output
    }


# =========================================================
# CODER NODE (STRICT EXECUTION ONLY)
# =========================================================
def coder_node(state):
    state = init_state(state)

    prompt = f"""
USER REQUEST:
{state.get("user_request")}

PLAN:
{state.get("plan", "")}

DATA:
df is available pandas dataframe

RULES:
- Execute ONLY the plan
- No extra analysis or assumptions
- Use any standard Python libraries
- Import only if required
- All operations must use df
- Keep code minimal and runnable

Return ONLY Python code.
"""

    code = call_qwen_coder(prompt)

    state = log_step(state, "coder", code)

    return {
        **state,
        "code": code,
        "final_code": None
    }


# =========================================================
# REVIEWER NODE (LIGHTWEIGHT, NO FORMAT ENFORCEMENT)
# =========================================================
def reviewer_node(state):
    state = init_state(state)

    prompt = f"""
USER REQUEST:
{state.get("user_request")}

RESULT:
{state.get("execution_result")}

TASK:
Check if the result matches the user request.

RULES:
- Only check if result matches user request intent


Return ONLY:
APPROVED or REJECTED
"""

    review = call_qwen_reviewer(prompt).strip().upper()

    state = log_step(state, "reviewer", review)

    return {
        **state,
        "review": review,
        "approved": review == "APPROVED",
        "attempts": state.get("attempts", 0) + 1
    }


# =========================================================
# GEMMA REPORT NODE (NO HALLUCINATION)
# =========================================================
def gemma_writer_node(state):
    state = init_state(state)

    report = call_gemma(f"""
USER REQUEST:
{state.get("user_request")}

RESULT:
{state.get("execution_result")}

RULE:
- Only use provided result
- No invention of trends or values
- Keep it factual and simple
""")

    state = log_step(state, "gemma", report)

    return {
        **state,
        "report": report
    }


# =========================================================
# ROUTING
# =========================================================
def route_after_review(state):
    if state.get("approved"):
        return "gemma"

    if state.get("attempts", 0) >= 3:
        return "gemma"

    return "coder"


# =========================================================
# GRAPH BUILD
# =========================================================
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