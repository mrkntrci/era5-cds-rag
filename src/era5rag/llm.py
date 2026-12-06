"""Thin, provider-agnostic LLM wrapper. One function: complete(system, user) -> str.

Supported providers (set in .env):
  LLM_PROVIDER=openai             + OPENAI_API_KEY,    LLM_MODEL=<a small current chat model>
  LLM_PROVIDER=anthropic          + ANTHROPIC_API_KEY, LLM_MODEL=<a small current Claude model>
  LLM_PROVIDER=openai_compatible  + LLM_BASE_URL=http://localhost:11434/v1 (Ollama), LLM_MODEL=<e.g. qwen2.5:7b>

Deliberately no framework (LangChain/LlamaIndex): for a prototype you must be able to explain,
30 lines of explicit code beats a stack of abstractions.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

from .config import SETTINGS


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass
class CallLog:
    latency_s: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None


class OpenAILLM:
    def __init__(self, model: str, base_url: str | None = None):
        from openai import OpenAI

        key = os.getenv("OPENAI_API_KEY") or ("ollama" if base_url else None)
        self.client, self.model, self.last = OpenAI(api_key=key, base_url=base_url), model, CallLog()

    def complete(self, system: str, user: str) -> str:
        kwargs = dict(model=self.model, max_tokens=SETTINGS.llm_max_tokens,
                      messages=[{"role": "system", "content": system},
                                                  {"role": "user", "content": user}],
                      response_format={"type": "json_object"})
        if SETTINGS.llm_temperature is not None:
            kwargs["temperature"] = SETTINGS.llm_temperature
        t = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        u = getattr(resp, "usage", None)
        self.last = CallLog(time.perf_counter() - t, getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None),
                            resp.choices[0].finish_reason)
        return resp.choices[0].message.content or ""


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic

        self.client, self.model, self.last = anthropic.Anthropic(), model, CallLog()
        self.supports_temperature = True

    def complete(self, system: str, user: str) -> str:
        kwargs = dict(model=self.model, max_tokens=SETTINGS.llm_max_tokens, system=system,
                      messages=[{"role": "user", "content": user}])
        if SETTINGS.llm_temperature is not None and self.supports_temperature:
            kwargs["temperature"] = SETTINGS.llm_temperature
        t = time.perf_counter()
        try:
            resp = self.client.messages.create(**kwargs)
        except Exception as exc:  # newer SDKs / models may not accept temperature
            if "temperature" not in str(exc) or "temperature" not in kwargs:
                raise
            self.supports_temperature = False
            print("[llm] temperature not supported by this SDK/model; continuing without it")
            kwargs.pop("temperature")
            resp = self.client.messages.create(**kwargs)
        self.last = CallLog(time.perf_counter() - t, resp.usage.input_tokens, resp.usage.output_tokens,
                            getattr(resp, "stop_reason", None))
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def get_llm() -> LLM:
    if not SETTINGS.llm_model:
        raise RuntimeError("Set LLM_MODEL in .env (see .env.example).")
    p = SETTINGS.llm_provider
    if p == "openai":
        return OpenAILLM(SETTINGS.llm_model)
    if p == "openai_compatible":
        return OpenAILLM(SETTINGS.llm_model, base_url=SETTINGS.llm_base_url)
    if p == "anthropic":
        return AnthropicLLM(SETTINGS.llm_model)
    raise ValueError(f"Unknown LLM_PROVIDER {p!r}")
