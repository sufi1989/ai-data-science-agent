import requests
import time

OLLAMA_URL = "http://localhost:11434"


# -----------------------------
# CORE CALLER
# -----------------------------
def call_ollama(model: str, prompt: str, retries: int = 2, system: str = None) -> str:
    last_error = None

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }

    # NOTE: Ollama /generate ignores system in many setups
    # Keep it only if your local build supports it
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
            time.sleep(1.5 * (attempt + 1))  # exponential backoff

    raise RuntimeError(f"Ollama call failed ({model}): {str(last_error)}")


# -----------------------------
# MODEL REGISTRY
# -----------------------------
MODEL_REGISTRY = {
    "planner": "deepseek-r1:14b",
    "coder": "qwen2.5-coder:14b",
    "reviewer": "qwen2.5:14b",
    "gemma": "gemma4:26b-a4b-it-qat",
    "executor": "qwen3.5-claude-coder:9b"
}


# -----------------------------
# ROLE CALLER
# -----------------------------
def call_model(role: str, prompt: str, system: str = None) -> str:
    if role not in MODEL_REGISTRY:
        raise ValueError(f"Unknown role: {role}")

    model = MODEL_REGISTRY[role]
    return call_ollama(model, prompt, system=system)


# -----------------------------
# BACKWARD COMPATIBILITY LAYER
# -----------------------------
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