import json
import os
import re
import time
from typing import Any, Protocol

import httpx

from clipsmith.llm_runtime.models import LLMResponse, ModelPricing


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLMProvider(Protocol):
    provider_name: str
    model_name: str

    def generate(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> LLMResponse: ...


class OllamaProvider:
    def __init__(
        self,
        model_name: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout_sec: float = 90.0,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def generate(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> LLMResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model_name,
            "format": "json",
            "stream": False,
            "options": {"temperature": temperature, "num_predict": 512, "repeat_penalty": 1.15},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = str(data["message"]["content"])
        p_tok = int(data.get("prompt_eval_count") or approx_tokens(system_prompt + user_prompt))
        c_tok = int(data.get("eval_count") or approx_tokens(text))
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=elapsed_ms,
            cost_usd=0.0,
        )


class OpenAICompatibleCloudProvider:
    """Supports OpenAI, Groq, OpenRouter, or Gemini OpenAI-compatible endpoints via env vars."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        pricing: ModelPricing | None = None,
        timeout_sec: float = 45.0,
    ) -> None:
        self.provider_name = "cloud_openai_compat"
        self.model_name = os.getenv("CLIPSMITH_CLOUD_MODEL") or model_name
        self.api_key = api_key or os.getenv("CLIPSMITH_CLOUD_API_KEY", "")
        self.base_url = os.getenv("CLIPSMITH_CLOUD_BASE_URL", base_url).rstrip("/")
        self.pricing = pricing or ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60)
        self.timeout_sec = timeout_sec

    def generate(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("CLIPSMITH_CLOUD_API_KEY is not set")
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        time.sleep(3.2)
        last_exc: Exception | None = None
        data: dict[str, Any] = {}
        with httpx.Client(timeout=self.timeout_sec) as client:
            for attempt in range(8):
                try:
                    resp = client.post(
                        f"{self.base_url}/chat/completions", headers=headers, json=payload
                    )
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 7:
                        wait_s = float(resp.headers.get("Retry-After", min(5 * (attempt + 1), 35)))
                        time.sleep(min(wait_s, 65.0))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    _ = str(data["choices"][0]["message"]["content"])
                    break
                except (
                    httpx.TimeoutException,
                    httpx.TransportError,
                    KeyError,
                    IndexError,
                    ValueError,
                ) as exc:
                    last_exc = exc
                    if attempt < 7:
                        time.sleep(min(5 * (attempt + 1), 35))
                        continue
                    raise
            else:
                if last_exc is not None:
                    raise last_exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens") or approx_tokens(system_prompt + user_prompt))
        c_tok = int(usage.get("completion_tokens") or approx_tokens(text))
        cost = self.pricing.estimate_cost(p_tok, c_tok)
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=elapsed_ms,
            cost_usd=cost,
        )


class SimulatedProvider:
    """Deterministic local/cloud simulator with realistic token and cost accounting."""

    def __init__(
        self,
        provider_name: str,
        model_name: str,
        pricing: ModelPricing,
        simulated_latency_ms: float = 12.0,
        quality_boost: int = 0,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self.pricing = pricing
        self.simulated_latency_ms = simulated_latency_ms
        self.quality_boost = quality_boost

    def generate(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> LLMResponse:
        text_match = re.search(r"TRANSCRIPT:\n(.+)$", user_prompt, flags=re.DOTALL)
        clip_text = text_match.group(1).strip() if text_match else user_prompt
        words = clip_text.split()
        first_sentence = re.split(r"[.!?]", clip_text)[0].strip().lower()

        hook = 4 if ("?" in first_sentence or len(first_sentence.split()) <= 16) else 3
        if first_sentence.startswith(("and ", "so ", "but ", "um ", "uh ")):
            hook = 2
        digits = sum(1 for w in words if any(ch.isdigit() for ch in w))
        insight = min(5, 3 + (1 if digits >= 2 else 0) + (1 if len(words) >= 65 else 0))
        self_contained = 2 if first_sentence.startswith(("that ", "this ", "it ", "they ")) else 4
        emotional = min(
            5, (4 if ("!" in clip_text or "?" in clip_text) else 3) + self.quality_boost
        )
        clean = 4 if clip_text[-1:] in ".!?" else 3

        out = json.dumps(
            {
                "hook_strength": hook,
                "self_contained": self_contained,
                "insight_density": insight,
                "emotional_pull": emotional,
                "clean_boundaries": clean,
                "rationale": f"Scored by {self.model_name} ({self.provider_name}).",
            }
        )
        p_tok = approx_tokens(system_prompt + user_prompt)
        c_tok = approx_tokens(out)
        return LLMResponse(
            text=out,
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=self.simulated_latency_ms,
            cost_usd=self.pricing.estimate_cost(p_tok, c_tok),
        )
