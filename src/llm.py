"""Thin client for a local Ollama server (Llama 3)."""
import requests

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT_SECONDS


class LLMError(Exception):
    """Raised when the local LLM cannot produce an answer."""


def is_ollama_running(timeout=2):
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def chat(messages):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 450},
    }
    try:
        response = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload,
                                 timeout=OLLAMA_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise LLMError(f"Could not reach Ollama at {OLLAMA_BASE_URL}.") from exc

    if response.status_code != 200:
        hint = " Run `ollama pull llama3` if the model is missing." if response.status_code == 404 else ""
        raise LLMError(f"Ollama returned HTTP {response.status_code}.{hint}")

    try:
        content = response.json()["message"]["content"]
    except (ValueError, KeyError) as exc:
        raise LLMError("Ollama returned an unexpected response format.") from exc
    return content.strip()
