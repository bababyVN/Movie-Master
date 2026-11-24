"""Minimal OpenAI-compatible chat client (OpenRouter, Ollama, OpenAI) with cache and spend limit.

No third-party dependency: uses urllib. API keys come from environment variables only.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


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
        if key_env and not self.api_key:
            raise LLMError(f"set the {key_env} environment variable (or put it in .env)")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        key = hashlib.sha256(json.dumps([self.provider, self.model, system, user, temperature]).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            self.usage.cached += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))["content"]
        if self.usage.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(f"LLM spend limit {self.max_cost_usd} USD reached")

        body = {"model": self.model, "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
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
        self.usage.calls += 1
        self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.usage.cost_usd += float(usage.get("cost") or 0.0)
        cache_file.write_text(json.dumps({"content": content, "usage": usage}), encoding="utf-8")
        return content


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines into os.environ without overriding existing variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
