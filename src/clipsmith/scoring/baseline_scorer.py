import json
import re
import time
from typing import Protocol

import httpx
from pydantic import ValidationError

from clipsmith.schemas.clip import ClipCandidate, ClipRubricScore, ScoredClip

RUBRIC_SYSTEM_PROMPT = (
    "You are an expert video editor scoring a transcript clip (20-90s) for short-form social "
    "media potential.\nScore each dimension from 1 to 5 (integers only):\n"
    "- hook_strength: 1=weak/filler start, 3=clear topic, 5=strong curiosity/bold claim\n"
    "- self_contained: 1=needs prior context, 3=mostly clear, 5=complete standalone idea\n"
    "- insight_density: 1=rambling, 3=one clear takeaway, 5=dense actionable framework/metric\n"
    "- emotional_pull: 1=flat exposition, 3=relatable, 5=high stakes/surprise/conviction\n"
    "- clean_boundaries: 1=cuts mid-thought, 3=sentence boundary, 5=snaps cleanly at both ends\n\n"
    "Respond ONLY with valid JSON matching this exact schema:\n"
    '{"hook_strength": 4, "self_contained": 4, "insight_density": 4, '
    '"emotional_pull": 3, "clean_boundaries": 5, '
    '"rationale": "One concise sentence explaining the score."}'
)


class TextCompleter(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class OllamaCompleter:
    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout_sec: float = 45.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["message"]["content"])


class HeuristicFallbackCompleter:
    """Deterministic local fallback scorer when Ollama daemon is unavailable."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        text_match = re.search(r"TRANSCRIPT:\n(.+)\$", user_prompt, flags=re.DOTALL)
        clip_text = text_match.group(1).strip() if text_match else user_prompt
        words = clip_text.split()
        first_sentence = re.split(r"[.!?]", clip_text)[0].strip().lower()

        hook = 4 if ("?" in first_sentence or len(first_sentence.split()) <= 16) else 3
        if first_sentence.startswith(("and ", "so ", "but ", "um ", "uh ")):
            hook = 2

        digits = sum(1 for w in words if any(ch.isdigit() for ch in w))
        insight = min(5, 3 + (1 if digits >= 2 else 0) + (1 if len(words) >= 65 else 0))
        self_contained = 2 if first_sentence.startswith(("that ", "this ", "it ", "they ")) else 4
        emotional = 4 if ("!" in clip_text or "?" in clip_text) else 3
        clean = 4 if clip_text[-1:] in ".!?" else 3

        return json.dumps(
            {
                "hook_strength": hook,
                "self_contained": self_contained,
                "insight_density": insight,
                "emotional_pull": emotional,
                "clean_boundaries": clean,
                "rationale": "Deterministic lexical-boundary baseline score.",
            }
        )


def _extract_json_blob(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def score_candidate_with_retries(
    candidate: ClipCandidate,
    completer: TextCompleter,
    model_name: str,
    max_retries: int = 2,
) -> ScoredClip:
    base_user_prompt = f"DURATION: {candidate.duration_sec:.1f}s\nTRANSCRIPT:\n{candidate.text}"
    user_prompt = base_user_prompt
    t0 = time.perf_counter()
    last_error = ""

    for attempt in range(max_retries + 1):
        raw_output = completer.complete(RUBRIC_SYSTEM_PROMPT, user_prompt)
        try:
            blob = _extract_json_blob(raw_output)
            parsed = ClipRubricScore.model_validate_json(blob)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ScoredClip(
                candidate=candidate,
                score=parsed,
                overall_score=parsed.overall_score,
                model_name=model_name,
                latency_ms=elapsed_ms,
                retries_used=attempt,
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            user_prompt = (
                f"{base_user_prompt}\n\n"
                f"Your previous output failed JSON schema validation with error:\n{last_error}\n"
                "Return ONLY valid JSON with integer scores 1-5 and a rationale string."
            )

    raise RuntimeError(f"Failed structured output after {max_retries + 1} attempts: {last_error}")
