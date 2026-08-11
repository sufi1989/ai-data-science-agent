import requests
import time

OLLAMA_URL = "http://localhost:11434"


# =========================================================
# CORE CALLER
# =========================================================
def call_ollama(model: str, prompt: str, retries: int = 2, system: str = None) -> str:
    """
    Low-level Ollama API wrapper with retry logic.
    """
    last_error = None

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }

    if system is not None:
        payload["system"] = system

    for attempt in range(retries + 1):
        try:
            response = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json=payload,
                timeout=300
            )

            response.raise_for_status()
            return response.json()["response"]

        except Exception as e:
            last_error = e
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Ollama call failed ({model}): {str(last_error)}")


# =========================================================
# MODEL REGISTRY
# =========================================================
MODEL_REGISTRY = {
    "planner": "deepseek-r1:14b",
    "coder": "qwen2.5-coder:14b",
    "reviewer": "qwen2.5:14b",
    "gemma": "gemma4:26b-a4b-it-qat",
    "executor": "qwen3.5-claude-coder:9b"
}


# =========================================================
# ROLE CALLER
# =========================================================
def call_model(role: str, prompt: str, system: str = None) -> str:
    """
    Role-based routing layer.
    """
    if role not in MODEL_REGISTRY:
        raise ValueError(f"Unknown role: {role}")

    return call_ollama(MODEL_REGISTRY[role], prompt, system=system)


# =========================================================
# BACKWARD COMPATIBILITY WRAPPERS
# =========================================================
def call_deepseek(prompt: str) -> str:
    return call_model("planner", prompt)


def call_qwen_coder(prompt: str) -> str:
    return call_model("coder", prompt)


def call_qwen_reviewer(prompt: str) -> str:
    return call_model("reviewer", prompt)


def call_gemma(prompt: str) -> str:
    return call_model("gemma", prompt)


def call_executor_model(prompt: str) -> str:
    return call_model("executor", prompt)


# =========================================================
# CONTEXT ENGINE (MEMORY LAYER)
# =========================================================
def build_context_prompt(state: dict, base_prompt: str) -> str:
    """
    Inject structured memory into LLM prompts.
    """

    context_blocks = []

    if state.get("user_request"):
        context_blocks.append(f"[USER REQUEST]\n{state['user_request']}")

    if state.get("plan"):
        context_blocks.append(f"[PLAN]\n{state['plan']}")

    if state.get("profile_summary"):
        context_blocks.append(f"[DATA PROFILE]\n{state['profile_summary']}")

    if state.get("execution_result"):
        context_blocks.append(f"[LAST RESULT]\n{state['execution_result']}")

    if state.get("transformations"):
        context_blocks.append(f"[TRANSFORMATIONS]\n{state['transformations']}")

    if state.get("artifacts"):
        context_blocks.append(f"[ARTIFACTS]\n{state['artifacts']}")

    if state.get("step_history"):
        context_blocks.append(f"[SESSION HISTORY]\n{state['step_history'][-5:]}")

    context = "\n\n".join(context_blocks)

    return f"""
{context}

------------------------
TASK:
{base_prompt}
"""


# =========================================================
# REPAIR PROMPT BUILDER
# =========================================================
def build_repair_prompt(state: dict, error: str, code: str) -> str:
    """
    Used by executor auto-fix loop.
    """

    base_prompt = f"""
Fix this Python code.

CODE:
{code}

ERROR:
{error}

Return ONLY corrected code.
"""

    return build_context_prompt(state, base_prompt)