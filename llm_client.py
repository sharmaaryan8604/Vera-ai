import json
import os
import time
from typing import Optional
from urllib import error as urlerror, request as urlrequest

GEMINI_FALLBACK_CHAIN = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.0-flash",
]


def _cfg():
    return (
        os.getenv("LLM_PROVIDER", "gemini").lower(),
        os.getenv("LLM_API_KEY", ""),
        os.getenv("LLM_MODEL", ""),
        os.getenv("OLLAMA_URL", "http://localhost:11434"),
    )


def get_model_label() -> str:
    provider, _, model, _ = _cfg()
    defaults = {
        "gemini": "gemini-3.5-flash-lite",
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
        "deepseek": "deepseek-chat",
        "ollama": "llama3",
    }
    return f"{provider}:{model or defaults.get(provider, 'default')}"


def _call_gemini_once(
    model_name: str,
    api_key: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    timeout: float,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    gen_cfg = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
        "safetySettings": [
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        ],
    }
    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {data}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    if not parts or "text" not in parts[0]:
        raise RuntimeError(f"Gemini returned empty parts: {candidates[0]}")
    return parts[0]["text"]


def complete(
    system: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 350,
    json_mode: bool = False,
    deadline: Optional[float] = None,
) -> str:
    provider, api_key, model, ollama_url = _cfg()

    if provider == "gemini":
        models = []
        for m in ([model] if model else []) + GEMINI_FALLBACK_CHAIN:
            if m and m not in models:
                models.append(m)

        last_err = None
        for idx, m in enumerate(models):
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= 1.2:
                    break
                req_timeout = min(6.5, remaining - 0.5)
            else:
                req_timeout = 12.0

            try:
                return _call_gemini_once(
                    m, api_key, system, prompt, temperature, max_tokens, json_mode, req_timeout
                )
            except urlerror.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                last_err = RuntimeError(f"LLM HTTP {e.code} ({m}): {err_body[:200]}")
                if e.code in (404, 429, 500, 502, 503, 504) and idx < len(models) - 1:
                    time.sleep(0.15)
                    continue
                raise last_err from e
            except Exception as e:
                last_err = e
                if idx < len(models) - 1:
                    continue
                raise
        raise last_err or RuntimeError("All Gemini fallback models exhausted")

    if provider == "ollama":
        m = model or "llama3"
        payload = {
            "model": m,
            "prompt": f"{system}\n\n{prompt}",
            "stream": False,
            "options": {"temperature": temperature},
        }
        req = urlrequest.Request(
            f"{ollama_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlrequest.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))["response"]

    endpoints = {
        "openai": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
        "groq": ("https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
        "deepseek": ("https://api.deepseek.com/v1/chat/completions", "deepseek-chat"),
    }
    url, default_model = endpoints[provider]
    payload = {
        "model": model or default_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode and provider in ("openai", "groq"):
        payload["response_format"] = {"type": "json_object"}
    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urlrequest.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]