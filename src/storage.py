import os
import json
from datetime import datetime
import nbformat as nbf
import pandas as pd


# -----------------------------
# Safe JSON
# -----------------------------
def make_json_safe(obj):
    try:
        json.dumps(obj)
        return obj
    except:
        return str(obj)


# -----------------------------
# Safe stringify
# -----------------------------
def safe_str(obj, max_len=5000):
    try:
        if isinstance(obj, pd.DataFrame):
            obj = obj.to_string()

        text = str(obj)
        return text[:max_len] + ("\n...[truncated]" if len(text) > max_len else "")
    except:
        return str(obj)


# -----------------------------
# Notebook Builder
# -----------------------------
def save_notebook(state, run_path):
    nb = nbf.v4.new_notebook()
    cells = []

    # -------------------------
    # USER REQUEST
    # -------------------------
    cells.append(nbf.v4.new_markdown_cell(
        f"# User Request\n\n{state.get('user_request', '')}"
    ))

    # -------------------------
    # DATA PROFILE
    # -------------------------
    if state.get("profile"):
        try:
            profile_str = json.dumps(state["profile"], indent=2)
        except:
            profile_str = str(state["profile"])

        cells.append(nbf.v4.new_markdown_cell(
            f"## Dataset Profile\n\n```json\n{profile_str}\n```"
        ))

    # -------------------------
    # PLAN
    # -------------------------
    cells.append(nbf.v4.new_markdown_cell(
        f"## Plan\n\n{state.get('plan', '')}"
    ))

    # -------------------------
    # CODE
    # -------------------------
    cells.append(nbf.v4.new_code_cell(
        state.get("final_code", state.get("code", ""))
    ))

    # -------------------------
    # EXECUTION RESULT
    # -------------------------
    exec_result = state.get("execution_result", "")
    exec_result = safe_str(exec_result)

    cells.append(nbf.v4.new_markdown_cell(
        f"## Execution Result\n\n```\n{exec_result}\n```"
    ))

    # -------------------------
    # REVIEW
    # -------------------------
    cells.append(nbf.v4.new_markdown_cell(
        f"## Reviewer Decision\n\n{state.get('review', '')}"
    ))

    # -------------------------
    # GEMMA REPORT
    # -------------------------
    if state.get("report"):
        cells.append(nbf.v4.new_markdown_cell(
            f"## Final Report (Gemma)\n\n{state['report']}"
        ))

    nb["cells"] = cells

    notebook_path = os.path.join(run_path, "report.ipynb")

    with open(notebook_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    return notebook_path


# -----------------------------
# Save Full Run
# -----------------------------
def save_run(state, base_dir="runs"):
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_path = os.path.join(base_dir, run_id)

    os.makedirs(run_path, exist_ok=True)

    # -------------------------
    # REQUEST
    # -------------------------
    with open(os.path.join(run_path, "request.txt"), "w", encoding="utf-8") as f:
        f.write(state.get("user_request", ""))

    # -------------------------
    # PLAN
    # -------------------------
    with open(os.path.join(run_path, "plan.txt"), "w", encoding="utf-8") as f:
        f.write(state.get("plan", ""))

    # -------------------------
    # CODE
    # -------------------------
    with open(os.path.join(run_path, "code.py"), "w", encoding="utf-8") as f:
        f.write(state.get("final_code", state.get("code", "")))

    # -------------------------
    # EXECUTION RESULT
    # -------------------------
    with open(os.path.join(run_path, "execution_output.txt"), "w", encoding="utf-8") as f:
        f.write(safe_str(state.get("execution_result", "")))

    # -------------------------
    # REVIEW
    # -------------------------
    with open(os.path.join(run_path, "review.txt"), "w", encoding="utf-8") as f:
        f.write(state.get("review", ""))

    # -------------------------
    # GEMMA REPORT
    # -------------------------
    if state.get("report"):
        with open(os.path.join(run_path, "report.md"), "w", encoding="utf-8") as f:
            f.write(state["report"])

    # -------------------------
    # SAFE STATE JSON
    # -------------------------
    safe_state = {k: make_json_safe(v) for k, v in state.items()}

    with open(os.path.join(run_path, "state.json"), "w", encoding="utf-8") as f:
        json.dump(safe_state, f, indent=2)

    # -------------------------
    # NOTEBOOK
    # -------------------------
    save_notebook(state, run_path)

    return run_path