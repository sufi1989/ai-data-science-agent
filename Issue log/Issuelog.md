# Issue Log: `__import__ not found` Error in Executor

| Category | Details |
|----------|--------|
| Location | `executor.py` → Executor Node (`exec()` runtime setup) |
| Issue Summary | Python execution fails with `__import__ not found`, breaking all import statements like `pandas`, `numpy` |
| Blocked Operations | `import pandas`, `import numpy`, all external library imports |
| Root Cause | Custom `SAFE_BUILTINS` replaced Python builtins and removed `__import__`, which is required for import system |
| Problematic Code | `SAFE_BUILTINS = {...}` and `global_vars = {"__builtins__": SAFE_BUILTINS}` |
| Impact | All imports fail, LLM-generated code cannot run, pipeline returns REJECTED, runtime becomes unusable |
| Original Intent | Create sandboxed execution environment to restrict unsafe operations and system access |
| Why It Failed | Python imports depend on `__import__`, and builtins are tightly coupled; removing them breaks interpreter behavior |
| Fix Applied | Restored full builtins using `import builtins` and `SAFE_BUILTINS = dict(vars(builtins))` |
| Hardening (Optional) | Removed risky functions using `SAFE_BUILTINS.pop("eval", None)`, `pop("exec", None)`, `pop("open", None)` |
| Final Outcome | Imports restored, pandas/numpy work, execution stable, sandbox no longer breaks Python runtime |
| Key Takeaway | You must start from full Python builtins and selectively restrict — not rebuild a minimal interpreter |


# Issue Log: Execution Output Not Passed to Reviewer LLM

| Category | Details |
|----------|--------|
| Location | `executor.py` → `executor_node()` |
| Issue Summary | The execution output from LLM-generated Python code is not being captured in `state`, causing downstream LLMs (reviewer + reporter) to operate without real execution results |
| Symptom | `execution_result` only contains `"Execution completed successfully"` instead of actual stdout or computed outputs |
| Root Cause | `print()` output is written to terminal (stdout) but not captured and stored into `state["execution_result"]` |
| Problematic Behavior | `exec(code, global_vars, local_vars)` runs code but does not redirect or capture `stdout` |
| Impact | Reviewer LLM makes decisions without real evidence, leading to weak or incorrect evaluation and hallucinated reports |
| Original Intent | Allow safe execution of generated Python code and pass results through pipeline for review and reporting |
| What Is Actually Happening | Execution succeeds, but all meaningful outputs (print statements, computed dicts, summaries) are lost outside the pipeline state |
| Example Failure Case | A script prints dataset summary → output appears in terminal but not in `state` → reviewer sees only success flag |
| Fix Required | Capture stdout using `io.StringIO()` and store execution output into `state["execution_result"]` |

---

## Fix Concept (Required Change in `executor.py`)

```python
import io
import sys

buffer = io.StringIO()
old_stdout = sys.stdout
sys.stdout = buffer

try:
    exec(code, global_vars, local_vars)
finally:
    sys.stdout = old_stdout

output = buffer.getvalue()