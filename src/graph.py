from src.llm import call_deepseek, call_qwen_coder, call_qwen_reviewer


# -------------------
# PLANNER (GENERIC)
# -------------------
def planner_node(state):
    prompt = f"""
You are a senior data scientist and systems thinker.

USER REQUEST:
{state["user_request"]}

Your job:
1. Understand the problem
2. Decide what approach is needed (do NOT assume type of analysis)
3. Decide whether to use:
   - Python
   - SQL
   - Both
4. Design a step-by-step strategy to solve it
5. Focus on correctness, not format

Return a structured plan.
"""

    plan = call_deepseek(prompt)

    return {
        **state,
        "plan": plan
    }


# -------------------
# CODER
# -------------------
def coder_node(state):
    prompt = f"""
You are a senior data scientist and analytics engineer.

Convert this plan into executable code.

PLAN:
{state["plan"]}

RULES:
- Output ONLY code
- Use Python or SQL as needed
- Assume df exists unless SQL is required
- Include imports if Python
"""

    code = call_qwen_coder(prompt)

    return {
        **state,
        "code": code
    }


# -------------------
# REVIEWER
# -------------------
def reviewer_node(state):
    prompt = f"""
You are a strict binary evaluator.

Return ONLY one word:

APPROVED
or
REJECTED

No explanation. No punctuation.

USER REQUEST:
{state["user_request"]}

CODE:
{state.get("final_code")}

RESULT:
{state.get("execution_result")}
"""

    review = call_qwen_reviewer(prompt).strip().upper()

    approved = review == "APPROVED"

    return {
        **state,
        "review": review,
        "approved": approved
    }