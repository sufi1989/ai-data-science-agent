import os
import uuid
import builtins
import io  # ADDED
import sys  # ADDED
import matplotlib.pyplot as plt
from src.llm import call_ollama

EXECUTOR_MODEL = "rafw007/qwen35-claude-coder:9b"


# =========================================================
# SAFE BUILTINS (FIXED - NO BREAKAGE MODE)
# =========================================================
# Start from full Python builtins (IMPORTANT FIX)
SAFE_BUILTINS = dict(vars(builtins))

# Optional hardening: remove dangerous operations
SAFE_BUILTINS.pop("eval", None)
SAFE_BUILTINS.pop("exec", None)
SAFE_BUILTINS.pop("open", None)
SAFE_BUILTINS.pop("input", None)   # optional safety (can remove if needed)


# =========================================================
# SAVE PLOTS
# =========================================================
def save_plots(run_path: str, project_id: str):
    plots_dir = os.path.join(run_path, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plot_metadata = []

    figures = plt.get_fignums()

    for i, fig_num in enumerate(figures):
        fig = plt.figure(fig_num)

        plot_name = f"plot_{i + 1}_{uuid.uuid4().hex[:6]}.png"
        plot_path = os.path.join(plots_dir, plot_name)

        fig.savefig(plot_path, bbox_inches="tight")
        plt.close(fig)

        plot_metadata.append({
            "project_id": project_id,
            "figure_index": fig_num,
            "file_name": plot_name,
            "path": plot_path,
            "type": "matplotlib_plot"
        })

    return plot_metadata


# =========================================================
# EXECUTOR NODE
# =========================================================
def executor_node(state):
    code = state["code"]
    df = state.get("df")

    project_id = state.get("project_id", "default")
    run_path = state.get("run_path")

    max_iters = 5
    last_error = None

    logs = list(state.get("execution_logs", []))
    transformations = list(state.get("transformations", []))

    for attempt in range(max_iters):

        try:
            # =====================================================
            # EXECUTION ENVIRONMENT
            # =====================================================
            local_vars = {
                "df": df,
                "pd": None,
                "np": None
            }

            global_vars = {
                "__builtins__": SAFE_BUILTINS,
                "plt": plt,
                "pd": __import__("pandas"),
                "np": __import__("numpy")
            }

            # =====================================================
            # ADDED: STDOUT CAPTURE SETUP
            # =====================================================
            buffer = io.StringIO()      # ADDED
            old_stdout = sys.stdout     # ADDED
            sys.stdout = buffer         # ADDED

            try:
                exec(code, global_vars, local_vars)

            finally:
                # ADDED: restore stdout even if crash happens
                sys.stdout = old_stdout

            # ADDED: get all printed output
            output = buffer.getvalue()

            updated_df = local_vars.get("df", df)


            # =====================================================
            # TRACK TRANSFORMATION
            # =====================================================
            transformations.append({
                "step": len(transformations) + 1,
                "project_id": project_id,
                "before_shape": getattr(df, "shape", None),
                "after_shape": getattr(updated_df, "shape", None),
                "type": "execution_step"
            })

            df = updated_df

            # =====================================================
            # SAVE PLOTS
            # =====================================================
            plot_metadata = []

            if run_path and state.get("plot_config", {}).get("save", False):
                plot_metadata = save_plots(run_path, project_id)

            # =====================================================
            # SUCCESS
            # =====================================================
            logs.append({
                "event": "execution_success",
                "attempt": attempt + 1,
                "project_id": project_id
            })

            return {
                **state,
                "result": "SUCCESS",
                "execution_success": True,
                "execution_error": "",
                # CHANGED: now real execution output instead of static text
                "execution_result": output,  # ADDED/CHANGED
                "final_code": code,
                "mode": "python",

                "df": df,

                "execution_logs": logs,
                "transformations": transformations,

                "artifacts": {
                    **state.get("artifacts", {}),
                    "project_id": project_id,
                    "last_shape": getattr(df, "shape", None),
                    "plots": plot_metadata
                }
            }

        except Exception as e:
            last_error = str(e)

            logs.append({
                "event": "execution_error",
                "error": last_error,
                "attempt": attempt + 1,
                "project_id": project_id
            })

            fix_prompt = f"""
Fix this Python code.

PROJECT: {project_id}

CODE:
{code}

ERROR:
{last_error}

RULES:
- Fix only code
- No explanation
- Must run in pandas environment
- df is main dataframe
"""

            fixed = call_ollama(EXECUTOR_MODEL, fix_prompt)
            code = fixed.replace("```python", "").replace("```", "").strip()

    return {
        **state,
        "result": "FAILED",
        "execution_success": False,
        "execution_error": last_error,
        "execution_result": last_error,
        "final_code": code,
        "mode": "python",
        "execution_logs": logs,
        "transformations": transformations
    }