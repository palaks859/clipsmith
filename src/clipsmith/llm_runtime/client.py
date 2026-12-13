import hashlib
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from clipsmith.llm_runtime.models import LLMResponse
from clipsmith.llm_runtime.providers import LLMProvider
from clipsmith.llm_runtime.storage import TelemetryStore
from clipsmith.scoring.baseline_scorer import _extract_json_blob

T = TypeVar("T", bound=BaseModel)


def _validate_with_clamp(schema: type[T], raw_text: str) -> T:
    import json as _json

    obj = _json.loads(_extract_json_blob(raw_text))
    if isinstance(obj, dict):
        for fn, fi in schema.model_fields.items():
            if fn in obj and isinstance(obj[fn], (int, float)) and not isinstance(obj[fn], bool):
                for meta in fi.metadata:
                    if getattr(meta, "ge", None) is not None and obj[fn] < meta.ge:
                        obj[fn] = meta.ge
                    if getattr(meta, "le", None) is not None and obj[fn] > meta.le:
                        obj[fn] = meta.le
    return schema.model_validate(obj)


class UnifiedLLMClient:
    def __init__(self, store: TelemetryStore | None = None, use_cache: bool = True) -> None:
        self.store = store or TelemetryStore()
        self.use_cache = use_cache

    @staticmethod
    def _make_cache_key(provider_name: str, model_name: str, sys_p: str, usr_p: str) -> str:
        raw = f"{provider_name}::{model_name}::{sys_p}::{usr_p}".encode()
        return hashlib.sha256(raw).hexdigest()

    def complete_structured(
        self,
        provider: LLMProvider,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
        run_id: str,
        stage: str,
        max_retries: int = 2,
    ) -> tuple[T, LLMResponse, int]:
        cache_key = self._make_cache_key(
            provider.provider_name, provider.model_name, system_prompt, user_prompt
        )
        if self.use_cache:
            cached = self.store.get_cached(cache_key)
            if cached is not None:
                parsed_cached = _validate_with_clamp(schema, cached.text)
                self.store.log_call(run_id=run_id, stage=stage, resp=cached, retries=0)
                return parsed_cached, cached, 0

        current_prompt = user_prompt
        last_err = ""
        for attempt in range(max_retries + 1):
            resp = provider.generate(system_prompt=system_prompt, user_prompt=current_prompt)
            try:
                parsed = _validate_with_clamp(schema, resp.text)
                if self.use_cache:
                    self.store.set_cached(cache_key, resp)
                self.store.log_call(run_id=run_id, stage=stage, resp=resp, retries=attempt)
                return parsed, resp, attempt
            except (ValidationError, ValueError) as exc:
                last_err = str(exc)
                current_prompt = (
                    f"{user_prompt}\n\n"
                    f"Previous output failed JSON validation: {last_err}\n"
                    "Return ONLY valid JSON matching the schema."
                )

        raise RuntimeError(
            f"Structured generation failed after {max_retries + 1} tries: {last_err}"
        )
