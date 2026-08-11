import os
import json
from datetime import datetime
import nbformat as nbf
import pandas as pd


# =========================================================
# SAFE SERIALIZATION
# =========================================================
def make_json_safe(obj):
    """
    Ensures everything in state can be JSON serializable.
    """
    try:
        json.dumps(obj)
        return obj
    except Exception:
        return str(obj)


def safe_str(obj, max_len=5000):
    """
    Safe string conversion for logs/results.
    """
    try:
        if obj is None:
            return ""

        if isinstance(obj, pd.DataFrame):
            obj = obj.to_string()

        text = str(obj)
        return text[:max_len] + ("...[truncated]" if len(text) > max_len else "")
    except Exception:
        return str(obj)


# =========================================================
# DATAFRAME STORAGE
# =========================================================
def save_dataframe(df, path):
    try:
        if df is not None and isinstance(df, pd.DataFrame):
            df.to_csv(path, index=False)
    except Exception as e:
        with open(path + "_error.txt", "w", encoding="utf-8") as f:
            f.write(str(e))


# =========================================================
# NOTEBOOK GENERATION
# =========================================================
def save_notebook(state, run_path):
    nb = nbf.v4.new_notebook()
    cells = []

    # -------------------------
    # USER REQUEST
    # -------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            f"# User Request\n\n{state.get('user_request', '')}"
        )
    )

    # -------------------------
    # PROFILE
    # -------------------------
    if state.get("profile"):
        try:
            profile_str = json.dumps(state["profile"], indent=2)
        except Exception:
            profile_str = str(state["profile"])

        cells.append(
            nbf.v4.new_markdown_cell(
                f"## Dataset Profile\n\n```json\n{profile_str}\n```"
            )
        )

    # -------------------------
    # PLAN
    # -------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            f"## Plan\n\n{state.get('plan', '')}"
        )
    )

    # -------------------------
    # CODE
    # -------------------------
    cells.append(
        nbf.v4.new_code_cell(
            state.get("final_code") or state.get("code") or ""
        )
    )

    # -------------------------
    # EXECUTION RESULT
    # -------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            f"## Execution Result\n\n```\n{safe_str(state.get('execution_result'))}\n```"
        )
    )

    # -------------------------
    # REVIEW
    # -------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            f"## Reviewer Decision\n\n{state.get('review', '')}"
        )
    )

    # -------------------------
    # REPORT
    # -------------------------
    if state.get("report"):
        cells.append(
            nbf.v4.new_markdown_cell(
                f"## Final Report\n\n{state['report']}"
            )
        )

    # -------------------------
    # TRANSFORMATIONS
    # -------------------------
    if state.get("transformations"):
        try:
            trans_str = json.dumps(state["transformations"], indent=2)
        except Exception:
            trans_str = str(state["transformations"])

        cells.append(
            nbf.v4.new_markdown_cell(
                f"## Transformations\n\n```json\n{trans_str}\n```"
            )
        )

    # -------------------------
    # PLOTS (SAFE)
    # -------------------------
    plots = (state.get("artifacts") or {}).get("plots") or []

    if isinstance(plots, list) and plots:
        plot_lines = []
        plot_cells = []

        for p in plots:
            if not isinstance(p, dict):
                continue

            file_name = p.get("file_name", "unknown")
            path = p.get("path", "")
            plot_type = p.get("type", "plot")

            plot_lines.append(f"- {file_name} ({plot_type})")

            if path and path.endswith((".png", ".jpg", ".jpeg")):
                plot_cells.append(
                    nbf.v4.new_code_cell(
                        f"from IPython.display import Image\nImage(filename='{path}')"
                    )
                )

        cells.append(
            nbf.v4.new_markdown_cell(
                "## Generated Plots\n\n" + "\n".join(plot_lines)
            )
        )

        cells.extend(plot_cells)

    nb["cells"] = cells

    notebook_path = os.path.join(run_path, "report.ipynb")

    with open(notebook_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    return notebook_path


# =========================================================
# SAVE FULL RUN
# =========================================================
def save_run(state, base_dir="runs"):
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_path = os.path.join(base_dir, run_id)

    os.makedirs(run_path, exist_ok=True)

    # -------------------------
    # TEXT OUTPUTS
    # -------------------------
    def write(name, content):
        with open(os.path.join(run_path, name), "w", encoding="utf-8") as f:
            f.write(safe_str(content))

    write("request.txt", state.get("user_request"))
    write("plan.txt", state.get("plan"))
    write("code.py", state.get("final_code") or state.get("code"))
    write("execution_output.txt", state.get("execution_result"))
    write("review.txt", state.get("review"))
    write("report.md", state.get("report") if state.get("report") else "")

    # -------------------------
    # DATASETS
    # -------------------------
    save_dataframe(state.get("df"), os.path.join(run_path, "updated_data.csv"))
    save_dataframe(state.get("original_df"), os.path.join(run_path, "original_data.csv"))

    # -------------------------
    # STATE JSON
    # -------------------------
    safe_state = {k: make_json_safe(v) for k, v in state.items()}

    with open(os.path.join(run_path, "state.json"), "w", encoding="utf-8") as f:
        json.dump(safe_state, f, indent=2)

    # -------------------------
    # NOTEBOOK
    # -------------------------
    save_notebook(state, run_path)

    return run_path