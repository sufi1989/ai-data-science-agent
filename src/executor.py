import subprocess
import tempfile
import os
import sys
from src.llm import call_ollama


EXECUTOR_MODEL = "rafw007/qwen35-claude-coder:9b"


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
            timeout=60
        )

        os.remove(temp_path)

        success = result.returncode == 0
        output = result.stdout if success else result.stderr

        return success, output

    except Exception as e:
        return False, str(e)


# -----------------------------
# Executor node (LangGraph)
# -----------------------------
def executor_node(state):
    code = state["code"]
    max_iters = 5
    last_error = None

    for _ in range(max_iters):

        success, output = run_python(code)

        if success:
            return {
                **state,
                "result": "SUCCESS",
                "execution_result": output,
                "final_code": code
            }

        last_error = output

        fix_prompt = f"""
You are a senior software debugging agent.

The code failed during execution.

CODE:
{code}

ERROR:
{last_error}

TASK:
- Fix the code
- Ensure it runs in Python correctly
- Preserve original intent
- Return ONLY corrected code (no explanation)
"""

        fixed = call_ollama(EXECUTOR_MODEL, fix_prompt)

        # clean model output
        code = fixed.replace("```python", "").replace("```", "").strip()

    return {
        **state,
        "result": "FAILED",
        "execution_result": last_error,
        "final_code": code
    }