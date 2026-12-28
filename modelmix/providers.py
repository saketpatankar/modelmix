"""Tiny stdlib HTTP clients for chat models.

kinds:
  anthropic          Anthropic Messages API
  openai             any OpenAI-compatible /chat/completions (OpenAI, OpenRouter, Ollama, vLLM, ...)
  gemini             Google Generative Language API
Set "base_url" to point any kind at a proxy or a local server.
"""

import json
import os
import urllib.error
import urllib.request

DEFAULTS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com",
}


class ProviderError(RuntimeError):
    pass


def _post(url, headers, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:500]
        raise ProviderError(f"HTTP {e.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise ProviderError(f"network error: {e}") from None


def _key(cfg):
    env = cfg.get("api_key_env")
    if not env:
        return cfg.get("api_key", "")  # e.g. local servers that need no key
    key = os.environ.get(env)
    if not key:
        raise ProviderError(f"environment variable {env} is not set")
    return key


def complete(cfg: dict, prompt: str, timeout: int = 180) -> str:
    kind = cfg["kind"]
    base = cfg.get("base_url") or DEFAULTS.get(kind)
    if kind not in DEFAULTS:
        raise ProviderError(f"unknown kind '{kind}'")
    model, max_tokens = cfg["model"], int(cfg.get("max_tokens", 4096))
    extra = cfg.get("extra", {})

    if kind == "anthropic":
        data = _post(f"{base}/v1/messages",
                     {"x-api-key": _key(cfg), "anthropic-version": "2023-06-01"},
                     {"model": model, "max_tokens": max_tokens,
                      "messages": [{"role": "user", "content": prompt}], **extra}, timeout)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    elif kind == "openai":
        headers = {"authorization": f"Bearer {_key(cfg)}"} if cfg.get("api_key_env") or cfg.get("api_key") else {}
        data = _post(f"{base}/chat/completions", headers,
                     {"model": model, "messages": [{"role": "user", "content": prompt}], **extra}, timeout)
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    else:
        data = _post(f"{base}/v1beta/models/{model}:generateContent",
                     {"x-goog-api-key": _key(cfg)},
                     {"contents": [{"parts": [{"text": prompt}]}], **extra}, timeout)
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
    if not text.strip():
        raise ProviderError("empty response")
    return text
