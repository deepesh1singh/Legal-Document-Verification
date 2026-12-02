import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://10.14.20.23:11434")
MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
NETWORK_RETRY_ATTEMPTS = 3
NETWORK_RETRY_WAIT_SECONDS = 5
OLLAMA_CTX_TOKENS = 8192

def call_llm(prompt: str, temperature: float = 0.1, max_tokens: int = 4096) -> str:
    url = f"{OLLAMA_HOST}/api/generate"

    base_payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": OLLAMA_CTX_TOKENS,
            "top_p": 0.9
        }
    }

    last_connection_error = None
    for attempt in range(1, NETWORK_RETRY_ATTEMPTS + 1):
        try:
            return _call_llm_once(url, base_payload)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            last_connection_error = e
            if attempt < NETWORK_RETRY_ATTEMPTS:
                print(f"  Network error reaching {OLLAMA_HOST} (attempt {attempt}/{NETWORK_RETRY_ATTEMPTS}): "
                      f"{type(e).__name__}. Waiting {NETWORK_RETRY_WAIT_SECONDS}s before retrying...")
                time.sleep(NETWORK_RETRY_WAIT_SECONDS)
            else:
                print(f"  Network error reaching {OLLAMA_HOST} after {NETWORK_RETRY_ATTEMPTS} attempts. Giving up on this call.")
    raise last_connection_error

def _call_llm_once(url: str, base_payload: dict) -> str:
    payload = dict(base_payload)
    payload["format"] = "json"

    try:
        response = requests.post(url, json=payload, timeout=600)
        response.raise_for_status()
        data = response.json()
        out = data.get("response", "")
        if out.strip().startswith('{"error"'):
            pass 
        elif out.strip():
            return out
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        raise
    except Exception:
        pass

    response = requests.post(url, json=base_payload, timeout=600)
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")