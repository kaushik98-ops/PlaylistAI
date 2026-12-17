"""Provider-agnostic LLM interface + Groq implementation + circuit breaker."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Protocol

import httpx

from app.config import Settings


class LLMError(Exception):
    pass


class LLMClient(Protocol):
    name: str

    async def complete_json(self, *, system: str, user: str, temperature: float, timeout: float) -> dict[str, Any]: ...


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown_s: float = 30.0) -> None:
        self.threshold, self.cooldown_s = threshold, cooldown_s
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def open(self) -> bool:
        if self.opened_at is None:
            return False
        if time.monotonic() - self.opened_at > self.cooldown_s:  # half-open: allow a probe
            self.opened_at, self.failures = None, self.threshold - 1
            return False
        return True

    def record(self, ok: bool) -> None:
        if ok:
            self.failures, self.opened_at = 0, None
        else:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.monotonic()


class GroqClient:
    """Groq chat completions (OpenAI-compatible). Default model: openai/gpt-oss-120b with JSON mode."""

    name = "groq"

    def __init__(self, api_key: str, model: str, reasoning_effort: str = "low") -> None:
        self.api_key, self.model, self.effort = api_key, model, reasoning_effort
        self.breaker = CircuitBreaker()
        self._http = httpx.AsyncClient(base_url="https://api.groq.com/openai/v1")

    async def complete_json(self, *, system: str, user: str, temperature: float, timeout: float) -> dict[str, Any]:
        if self.breaker.open:
            raise LLMError("circuit open")
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            # gpt-oss is a reasoning model: reasoning tokens share the completion budget, so keep headroom.
            "max_completion_tokens": 3000,
            "include_reasoning": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.effort:
            payload["reasoning_effort"] = self.effort
        last: Exception | None = None
        for attempt in range(2):  # one retry with backoff
            try:
                r = await self._http.post(
                    "/chat/completions", json=payload, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=timeout
                )
                r.raise_for_status()
                data = json.loads(r.json()["choices"][0]["message"]["content"])
                self.breaker.record(True)
                return dict(data)
            except (httpx.HTTPError, KeyError, json.JSONDecodeError, ValueError) as e:
                last = e
                await asyncio.sleep(0.15 * (attempt + 1))
        self.breaker.record(False)
        raise LLMError(str(last))


def make_llm(s: Settings) -> LLMClient | None:
    if s.llm_provider == "groq" and s.groq_api_key:
        return GroqClient(s.groq_api_key, s.groq_model, s.groq_reasoning_effort)
    return None  # deterministic fallbacks only
