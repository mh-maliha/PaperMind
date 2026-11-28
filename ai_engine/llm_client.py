"""Pluggable LLM client: local Ollama (default, free), OpenAI-compatible
servers (LM Studio, vLLM, OpenAI) or Anthropic.

Standard library only (urllib) so no SDK is required. Every PaperMind feature
works with the LLM switched off; when on, it adds abstractive summaries,
reviewer-style critiques, literature reviews and natural chat answers. All
LLM output is passed through `ai_engine.verification` before display.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_MODELS = {
    "ollama": "llama3.1",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
}


@dataclass
class LLMConfig:
    provider: str = "none"          # none | ollama | anthropic | openai
    api_key: str = ""
    model: str = ""
    base_url: str = ""              # Ollama host or OpenAI-compatible endpoint (LM Studio, vLLM, ...)
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout: int = 120

    @property
    def enabled(self) -> bool:
        if self.provider == "ollama":
            return True
        return self.provider in ("anthropic", "openai") and (bool(self.api_key) or bool(self.base_url))

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model or DEFAULT_MODELS.get(self.provider, '')}" if self.enabled else "off"

    @classmethod
    def from_settings(cls, s) -> "LLMConfig":
        """Build from config.LLMSettings."""
        return cls(s.provider, s.api_key, s.model, s.base_url, s.temperature, s.max_tokens, s.timeout)


class LLMError(RuntimeError):
    pass


def _post(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="ignore")[:500]
        raise LLMError(f"HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"Connection failed: {e.reason}") from e


def complete(cfg: LLMConfig, system: str, prompt: str) -> str:
    if not cfg.enabled:
        raise LLMError("No LLM configured")
    model = cfg.model or DEFAULT_MODELS.get(cfg.provider, "")
    if cfg.provider == "anthropic":
        data = _post(
            (cfg.base_url or "https://api.anthropic.com") + "/v1/messages",
            {"model": model, "max_tokens": cfg.max_tokens, "temperature": cfg.temperature,
             "system": system, "messages": [{"role": "user", "content": prompt}]},
            {"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01"}, cfg.timeout,
        )
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
    if cfg.provider == "openai":
        base = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        data = _post(
            base + "/chat/completions",
            {"model": model, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
            {"Authorization": f"Bearer {cfg.api_key}"}, cfg.timeout,
        )
        return data["choices"][0]["message"]["content"].strip()
    if cfg.provider == "ollama":
        host = (cfg.base_url or "http://localhost:11434").rstrip("/")
        data = _post(
            host + "/api/chat",
            {"model": model, "stream": False, "options": {"temperature": cfg.temperature},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
            {}, cfg.timeout,
        )
        return data.get("message", {}).get("content", "").strip()
    raise LLMError(f"Unknown provider {cfg.provider}")


SYSTEM = ("You are PaperMind, a careful research assistant. Base every statement strictly on the provided "
          "paper text. If something is not in the text, say so explicitly. Be concise and specific; keep numbers exact. "
          "Never invent citations, datasets, or results.")


def clip(text: str, n: int = 24000) -> str:
    return text if len(text) <= n else text[: n // 2] + "\n...\n" + text[-n // 2:]


def list_ollama_models(host: str = "http://localhost:11434", timeout: int = 3) -> list[str]:
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
    except Exception:
        return []


def health_check(cfg: LLMConfig) -> tuple[bool, str]:
    try:
        out = complete(cfg, "Reply with the single word OK.", "Say OK")
        return True, out[:50]
    except LLMError as e:
        return False, str(e)
