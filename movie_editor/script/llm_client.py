"""Minimal OpenAI-compatible chat & vision client (Gemini, OpenRouter, Ollama, OpenAI) with cache and spend limit.

No third-party dependency: uses urllib. API keys come from environment variables only.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}

_APPROX_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    low = model.lower()
    for name in sorted(_APPROX_PRICES_PER_1M, key=len, reverse=True):
        if name in low:
            in_p, out_p = _APPROX_PRICES_PER_1M[name]
            return (prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0
    return 0.0


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    pass


@dataclass
class LLMUsage:
    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class ChatClient:
    provider: str
    model: str
    cache_dir: Path
    max_cost_usd: float = 1.0
    timeout_s: int = 180
    max_retries: int = 2
    base_url: str | None = None
    usage: LLMUsage = field(default_factory=LLMUsage)

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise LLMError(f"unknown provider {self.provider}; use one of {sorted(PROVIDERS)}")
        default_url, key_env = PROVIDERS[self.provider]
        self.base_url = (self.base_url or os.environ.get("AME_LLM_BASE_URL") or default_url).rstrip("/")
        self.api_key = os.environ.get(key_env, "") if key_env else ""
        if not self.api_key and self.provider == "gemini":
            self.api_key = os.environ.get("GOOGLE_API_KEY", "")
        if key_env and not self.api_key:
            raise LLMError(f"set the {key_env} environment variable (or put it in .env)")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _send(self, messages: list[dict], cache_key: str, temperature: float) -> str:
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            self.usage.cached += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))["content"]
        if self.usage.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(f"LLM spend limit {self.max_cost_usd} USD reached")

        body = {"model": self.model, "temperature": temperature, "messages": messages}
        if self.provider == "openrouter":
            body["usage"] = {"include": True}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["X-Title"] = "AI Movie Auto Editor"

        last_error = ""
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
                if exc.code in (400, 401, 402, 403, 404):
                    raise LLMError(last_error) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = str(exc)
            time.sleep(2 * (attempt + 1))
        else:
            raise LLMError(f"LLM request failed after retries: {last_error}")

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected LLM response: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cost = float(usage.get("cost") or 0.0)
        if cost == 0.0 and self.provider != "ollama":
            cost = _estimate_cost(self.model, pt, ct)
        self.usage.calls += 1
        self.usage.prompt_tokens += pt
        self.usage.completion_tokens += ct
        self.usage.cost_usd += cost
        cache_file.write_text(json.dumps({"content": content, "usage": usage}), encoding="utf-8")
        return content

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        key = hashlib.sha256(json.dumps([self.provider, self.model, system, user, temperature]).encode()).hexdigest()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._send(messages, key, temperature)

    def complete_vision(self, system: str, user: str, images: list[Path | bytes], temperature: float = 0.1) -> str:
        raw_images = [img.read_bytes() if isinstance(img, Path) else bytes(img) for img in images]
        img_hashes = [hashlib.sha256(b).hexdigest()[:16] for b in raw_images]
        key = hashlib.sha256(
            json.dumps([self.provider, self.model, system, user, temperature, img_hashes]).encode()
        ).hexdigest()
        user_content: list[dict] = [{"type": "text", "text": user}]
        for raw in raw_images:
            b64 = base64.b64encode(raw).decode("ascii")
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
        return self._send(messages, key, temperature)


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines into os.environ without overriding existing variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
