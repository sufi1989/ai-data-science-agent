import subprocess
import tempfile
import os
import sys
import sqlite3
import pandas as pd
from src.llm import call_ollama


EXECUTOR_MODEL = "rafw007/qwen35-claude-coder:9b"


# -----------------------------
# Detect execution mode
# -----------------------------
def detect_mode(code: str):
    sql_keywords = [
        "SELECT", "FROM", "WHERE", "JOIN",
        "GROUP BY", "ORDER BY", "HAVING",
        "INSERT", "UPDATE", "DELETE"
    ]

    upper_code = code.upper()
    return "sql" if any(k in upper_code for k in sql_keywords) else "python"


# -----------------------------
# Run Python safely
# -----------------------------
def run_python(code: str):
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".py",
            mode="w",
            encoding="utf-8"
        ) as f:
            f.write(code)
            temp_path = f.name

        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=120
        )

        os.remove(temp_path)

        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stderr

    except Exception as e:
        return False, str(e)


# -----------------------------
# Run SQL safely
# -----------------------------
def run_sql(code: str, df: pd.DataFrame):
    try:
        conn = sqlite3.connect(":memory:")
        df.to_sql("data", conn, index=False, if_exists="replace")

        result_df = pd.read_sql_query(code, conn)
        conn.close()

        return True, result_df

    except Exception as e:
        return False, str(e)


# -----------------------------
# Executor Node
# -----------------------------
def executor_node(state):
    code = state["code"]
    df = state.get("df")

    mode = detect_mode(code)
    max_iters = 5
    last_error = None

    for _ in range(max_iters):

        # -------------------------
        # SQL MODE
        # -------------------------
        if mode == "sql":

            if df is None:
                return {
                    **state,
                    "result": "FAILED",
                    "execution_success": False,
                    "execution_error": "Missing dataframe for SQL execution",
                    "execution_result": "No dataframe provided",
                    "final_code": code,
                    "mode": "sql"
                }

            success, output = run_sql(code, df)

            if success:
                return {
                    **state,
                    "result": "SUCCESS",
                    "execution_success": True,
                    "execution_error": "",
                    "execution_result": output.to_string() if isinstance(output, pd.DataFrame) else str(output),
                    "final_code": code,
                    "mode": "sql",
                    "artifacts": {
                        **state.get("artifacts", {}),
                        "sql_result_df": output
                    }
                }

        # -------------------------
        # PYTHON MODE
        # -------------------------
        else:

            success, output = run_python(code)

            if success:
                return {
                    **state,
                    "result": "SUCCESS",
                    "execution_success": True,
                    "execution_error": "",
                    "execution_result": output,
                    "final_code": code,
                    "mode": "python",
                    "artifacts": {
                        **state.get("artifacts", {}),
                        "python_output": output
                    }
                }

        # -------------------------
        # ERROR HANDLING
        # -------------------------
        last_error = output

        fix_prompt = f"""
You are a senior data science debugging agent.

MODE: {mode}

CODE:
{code}

ERROR:
{last_error}

RULES:
- Fix code only
- No explanation
- Preserve intent
"""

        fixed = call_ollama(EXECUTOR_MODEL, fix_prompt)

        code = fixed.replace("```python", "").replace("```", "").strip()

    return {
        **state,
        "result": "FAILED",
        "execution_success": False,
        "execution_error": str(last_error),
        "execution_result": str(last_error),
        "final_code": code,
        "mode": mode
    }