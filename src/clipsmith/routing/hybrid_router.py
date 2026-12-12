import math
import uuid

from pydantic import BaseModel, Field

from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.providers import LLMProvider
from clipsmith.schemas.clip import ClipCandidate, ClipRubricScore, ScoredClip
from clipsmith.scoring.baseline_scorer import RUBRIC_SYSTEM_PROMPT


class RoutingPolicy(BaseModel):
    mode: str = Field(default="hybrid", pattern="^(local-only|cloud-only|hybrid)$")
    stage1_keep_ratio: float = Field(default=0.30, gt=0.0, le=1.0)
    max_cloud_candidates: int = Field(default=8, ge=1)
    max_run_budget_usd: float = Field(default=0.05, ge=0.0)
    min_confidence_spread: float = Field(default=0.05, ge=0.0)
    strict: bool = Field(default=True)


class RunMetrics(BaseModel):
    run_id: str
    mode: str
    candidates_total: int
    stage1_calls: int
    stage2_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_latency_ms: float
    total_cost_usd: float
    cache_hits: int
    fallback_events: int
    top_clips: list[ScoredClip]


class HybridClipRouter:
    def __init__(
        self,
        local_provider: LLMProvider,
        cloud_provider: LLMProvider,
        client: UnifiedLLMClient,
        policy: RoutingPolicy | None = None,
    ) -> None:
        self.local_provider = local_provider
        self.cloud_provider = cloud_provider
        self.client = client
        self.policy = policy or RoutingPolicy()

    def _score_batch(
        self,
        candidates: list[ClipCandidate],
        provider: LLMProvider,
        run_id: str,
        stage: str,
        budget_remaining_usd: float,
        fallback_provider: LLMProvider | None = None,
    ) -> tuple[list[ScoredClip], int, int, float, float, int, int]:
        results: list[ScoredClip] = []
        p_tok = 0
        c_tok = 0
        lat_ms = 0.0
        cost = 0.0
        cache_hits = 0
        fallbacks = 0

        effective_fallback = None if self.policy.strict else fallback_provider
        for cand in candidates:
            active_provider: LLMProvider | None = provider
            active_stage = stage
            if (
                effective_fallback is not None
                and provider.provider_name != effective_fallback.provider_name
                and cost >= budget_remaining_usd
            ):
                active_provider = fallback_provider
                active_stage = f"{stage}_budget_fallback"
                fallbacks += 1

            assert active_provider is not None
            user_prompt = f"DURATION: {cand.duration_sec:.1f}s\nTRANSCRIPT:\n{cand.text}"
            try:
                rubric, resp, retries = self.client.complete_structured(
                    provider=active_provider,
                    schema=ClipRubricScore,
                    system_prompt=RUBRIC_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    run_id=run_id,
                    stage=active_stage,
                )
            except Exception:
                if effective_fallback is None:
                    raise
                fallbacks += 1
                rubric, resp, retries = self.client.complete_structured(
                    provider=effective_fallback,
                    schema=ClipRubricScore,
                    system_prompt=RUBRIC_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    run_id=run_id,
                    stage=f"{stage}_error_fallback",
                )

            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            lat_ms += resp.latency_ms
            cost += resp.cost_usd
            if resp.cache_hit:
                cache_hits += 1

            results.append(
                ScoredClip(
                    candidate=cand,
                    score=rubric,
                    overall_score=rubric.overall_score,
                    model_name=f"{resp.provider}/{resp.model_name}",
                    latency_ms=resp.latency_ms,
                    retries_used=retries,
                )
            )

        return results, p_tok, c_tok, lat_ms, cost, cache_hits, fallbacks

    @staticmethod
    def _select_diverse_top_clips(
        ranked: list[ScoredClip],
        limit: int = 5,
        max_iou: float = 0.05,
        max_containment: float = 0.05,
    ) -> list[ScoredClip]:
        # Re-order ties to spread picks across distinct topic segments first
        seen_segments: set[int] = set()
        prioritized: list[ScoredClip] = []
        deferred: list[ScoredClip] = []
        for item in sorted(ranked, key=lambda s: s.overall_score, reverse=True):
            seg_id = item.candidate.segment_id
            if seg_id not in seen_segments:
                seen_segments.add(seg_id)
                prioritized.append(item)
            else:
                deferred.append(item)
        ordered = sorted(
            [*prioritized, *deferred],
            key=lambda s: (s.overall_score, s in prioritized),
            reverse=True,
        )

        selected: list[ScoredClip] = []
        for item in ordered:
            c = item.candidate
            c_dur = max(c.end_sec - c.start_sec, 1e-6)
            overlaps = False
            for kept in selected:
                k = kept.candidate
                k_dur = max(k.end_sec - k.start_sec, 1e-6)
                inter = max(0.0, min(c.end_sec, k.end_sec) - max(c.start_sec, k.start_sec))
                if inter <= 0.0:
                    continue
                union = c_dur + k_dur - inter
                iou = inter / max(union, 1e-6)
                containment = inter / min(c_dur, k_dur)
                if iou >= max_iou or containment >= max_containment:
                    overlaps = True
                    break
            if not overlaps:
                selected.append(item)
                if len(selected) >= limit:
                    break
        return selected

    def rank_candidates(self, candidates: list[ClipCandidate]) -> RunMetrics:
        run_id = uuid.uuid4().hex[:12]
        mode = self.policy.mode

        if mode == "local-only":
            scored, p_tok, c_tok, lat, cost, hits, fb = self._score_batch(
                candidates, self.local_provider, run_id, "stage1_local_only", 0.0
            )
            ranked = sorted(scored, key=lambda s: s.overall_score, reverse=True)
            return RunMetrics(
                run_id=run_id,
                mode=mode,
                candidates_total=len(candidates),
                stage1_calls=len(scored),
                stage2_calls=0,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_latency_ms=round(lat, 2),
                total_cost_usd=round(cost, 6),
                cache_hits=hits,
                fallback_events=fb,
                top_clips=self._select_diverse_top_clips(ranked, limit=5),
            )

        if mode == "cloud-only":
            scored, p_tok, c_tok, lat, cost, hits, fb = self._score_batch(
                candidates,
                self.cloud_provider,
                run_id,
                "stage2_cloud_only",
                self.policy.max_run_budget_usd,
                fallback_provider=self.local_provider,
            )
            ranked = sorted(scored, key=lambda s: s.overall_score, reverse=True)
            return RunMetrics(
                run_id=run_id,
                mode=mode,
                candidates_total=len(candidates),
                stage1_calls=0,
                stage2_calls=len(scored),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_latency_ms=round(lat, 2),
                total_cost_usd=round(cost, 6),
                cache_hits=hits,
                fallback_events=fb,
                top_clips=self._select_diverse_top_clips(ranked, limit=5),
            )

        # Hybrid: Stage 1 local filter drops bottom ~70%, Stage 2 cloud re-ranks top survivors
        s1_scored, p1, c1, lat1, cost1, hits1, fb1 = self._score_batch(
            candidates, self.local_provider, run_id, "stage1_local_filter", 0.0
        )
        s1_ranked = sorted(s1_scored, key=lambda s: s.overall_score, reverse=True)
        keep_n = min(
            self.policy.max_cloud_candidates,
            max(1, math.ceil(len(s1_ranked) * self.policy.stage1_keep_ratio)),
        )
        survivors = [
            item.candidate for item in self._select_diverse_top_clips(s1_ranked, limit=keep_n)
        ]

        s2_scored, p2, c2, lat2, cost2, hits2, fb2 = self._score_batch(
            survivors,
            self.cloud_provider,
            run_id,
            "stage2_cloud_rerank",
            self.policy.max_run_budget_usd,
            fallback_provider=self.local_provider,
        )
        s2_ranked = sorted(s2_scored, key=lambda s: s.overall_score, reverse=True)
        return RunMetrics(
            run_id=run_id,
            mode=mode,
            candidates_total=len(candidates),
            stage1_calls=len(s1_scored),
            stage2_calls=len(s2_scored),
            prompt_tokens=p1 + p2,
            completion_tokens=c1 + c2,
            total_latency_ms=round(lat1 + lat2, 2),
            total_cost_usd=round(cost1 + cost2, 6),
            cache_hits=hits1 + hits2,
            fallback_events=fb1 + fb2,
            top_clips=self._select_diverse_top_clips(s2_ranked, limit=5),
        )
