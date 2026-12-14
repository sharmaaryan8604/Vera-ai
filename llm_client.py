import json
import os
import time
from typing import Optional
from urllib import error as urlerror, request as urlrequest

GROQ_FALLBACK_CHAIN = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

RETIRED_GROQ_MODELS = {
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "groq/compound",
    "groq/compound-mini",
}

GEMINI_FALLBACK_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
]

RETIRED_GEMINI_MODELS = {
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-4-argon",
}


def _cfg():
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").strip()

    if provider == "gemini" and model in RETIRED_GEMINI_MODELS:
        model = "gemini-3.5-flash-lite"
    elif provider == "groq" and model in RETIRED_GROQ_MODELS:
        model = "openai/gpt-oss-120b"

    return provider, api_key, model, ollama_url


def get_model_label() -> str:
    provider, _, model, _ = _cfg()
    defaults = {
        "gemini": "gemini-3.5-flash-lite",
        "openai": "gpt-4o-mini",
        "groq": "openai/gpt-oss-120b",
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
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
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
        raise RuntimeError(f"Gemini ({model_name}) returned no candidates: {data}")

    parts = (candidates[0].get("content") or {}).get("parts") or []
    if not parts or "text" not in parts[0]:
        raise RuntimeError(f"Gemini ({model_name}) returned empty parts: {candidates[0]}")

    return parts[0]["text"]


def _call_openai_compat_once(
    url: str,
    api_key: str,
    model_name: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    timeout: float,
) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "VeraBot/1.0",
        },
    )
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _run_gemini_chain(
    api_key: str,
    preferred_model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    deadline: Optional[float],
) -> str:
    models = []
    for m in ([preferred_model] if preferred_model else []) + GEMINI_FALLBACK_CHAIN:
        if m and m not in models:
            models.append(m)

    last_err = None
    for idx, m in enumerate(models):
        if deadline is not None:
            remaining = deadline - time.time()
            if remaining <= 1.2:
                break
            req_timeout = min(9.0, remaining - 0.5)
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


def complete(
    system: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 350,
    json_mode: bool = False,
    deadline: Optional[float] = None,
) -> str:
    provider, api_key, model, ollama_url = _cfg()

    if provider == "groq":
        groq_url = "https://api.groq.com/openai/v1/chat/completions"
        models = []
        for m in ([model] if model else []) + GROQ_FALLBACK_CHAIN:
            if m and m not in models:
                models.append(m)

        last_err = None
        for idx, m in enumerate(models):
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= 1.2:
                    break
                req_timeout = min(6.0, remaining - 0.5)
            else:
                req_timeout = 10.0

            try:
                # Extra token headroom for reasoning models like gpt-oss-120b
                return _call_openai_compat_once(
                    groq_url,
                    api_key,
                    m,
                    system,
                    prompt,
                    temperature,
                    max(max_tokens, 450),
                    json_mode,
                    req_timeout,
                )
            except urlerror.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                last_err = RuntimeError(f"Groq HTTP {e.code} ({m}): {err_body[:200]}")
                if e.code in (400, 404, 429, 500, 502, 503, 504) and idx < len(models) - 1:
                    continue
                break
            except Exception as e:
                last_err = e
                if idx < len(models) - 1:
                    continue
                break

        # Seamless overflow to Gemini if GEMINI_API_KEY is set on the server
        gemini_backup_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_backup_key and (deadline is None or deadline - time.time() > 1.5):
            return _run_gemini_chain(
                gemini_backup_key,
                "gemini-3.5-flash-lite",
                system,
                prompt,
                temperature,
                max_tokens,
                json_mode,
                deadline,
            )

        raise last_err or RuntimeError("Groq failed and no GEMINI_API_KEY fallback set")

    if provider == "gemini":
        return _run_gemini_chain(
            api_key, model, system, prompt, temperature, max_tokens, json_mode, deadline
        )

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
        "deepseek": ("https://api.deepseek.com/v1/chat/completions", "deepseek-chat"),
    }
    if provider not in endpoints:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    url, default_model = endpoints[provider]
    req_timeout = min(9.0, deadline - time.time() - 0.5) if deadline else 12.0
    return _call_openai_compat_once(
        url,
        api_key,
        model or default_model,
        system,
        prompt,
        temperature,
        max_tokens,
        json_mode,
        req_timeout,
    )