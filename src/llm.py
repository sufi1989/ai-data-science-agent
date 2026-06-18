import requests
import time

OLLAMA_URL = "http://localhost:11434"


# -----------------------------
# CORE CALLER (WITH RETRY)
# -----------------------------
def call_ollama(model: str, prompt: str, retries: int = 2) -> str:
    last_error = None

    for _ in range(retries + 1):
        try:
            response = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=300
            )

            response.raise_for_status()
            return response.json()["response"]

        except Exception as e:
            last_error = e
            time.sleep(1)  # small backoff

    raise RuntimeError(f"Ollama call failed ({model}): {str(last_error)}")


# -----------------------------
# ROLE ROUTING
# -----------------------------
def call_deepseek(prompt: str) -> str:
    return call_ollama("deepseek-r1:14b", prompt)


def call_qwen_coder(prompt: str) -> str:
    return call_ollama("qwen2.5-coder:14b", prompt)


def call_qwen_reviewer(prompt: str) -> str:
    return call_ollama("qwen2.5:14b", prompt)


def call_gemma(prompt: str) -> str:
    return call_ollama("gemma4:26b-a4b-it-qat", prompt)


def call_executor_model(prompt: str) -> str:
    return call_ollama("qwen3.5-claude-coder:9b", prompt)