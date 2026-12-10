from pathlib import Path

from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.models import ModelPricing
from clipsmith.llm_runtime.providers import SimulatedProvider
from clipsmith.llm_runtime.storage import TelemetryStore
from clipsmith.routing.hybrid_router import HybridClipRouter, RoutingPolicy
from clipsmith.schemas.clip import ClipCandidate


def _sample_candidates(n: int = 12) -> list[ClipCandidate]:
    return [
        ClipCandidate(
            candidate_id=f"cand_{i}",
            source_id="src_test",
            segment_id=0,
            start_sec=float(i * 30),
            end_sec=float(i * 30 + 28),
            duration_sec=28.0,
            sentence_start_idx=i,
            sentence_end_idx=i + 1,
            text=f"Why does system {i} achieve 99.9% uptime across 40 regions? Clear engineering.",
        )
        for i in range(n)
    ]


def test_hybrid_is_cheaper_than_cloud_only_and_cache_works(tmp_path: Path) -> None:
    store = TelemetryStore(db_path=tmp_path / "test_telemetry.db")
    client = UnifiedLLMClient(store=store, use_cache=True)

    local_sim = SimulatedProvider(
        provider_name="ollama",
        model_name="llama3.2",
        pricing=ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
        simulated_latency_ms=15.0,
    )
    cloud_sim = SimulatedProvider(
        provider_name="cloud_openai_compat",
        model_name="gpt-4o-mini",
        pricing=ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
        simulated_latency_ms=180.0,
        quality_boost=1,
    )

    cands = _sample_candidates(12)

    cloud_router = HybridClipRouter(
        local_provider=local_sim,
        cloud_provider=cloud_sim,
        client=client,
        policy=RoutingPolicy(mode="cloud-only", max_run_budget_usd=1.0),
    )
    cloud_metrics = cloud_router.rank_candidates(cands)

    # Fresh store for hybrid run so cache hits don't skew initial cost comparison
    hybrid_store = TelemetryStore(db_path=tmp_path / "hybrid_telemetry.db")
    hybrid_client = UnifiedLLMClient(store=hybrid_store, use_cache=True)
    hybrid_router = HybridClipRouter(
        local_provider=local_sim,
        cloud_provider=cloud_sim,
        client=hybrid_client,
        policy=RoutingPolicy(mode="hybrid", stage1_keep_ratio=0.25, max_run_budget_usd=1.0),
    )
    hybrid_metrics = hybrid_router.rank_candidates(cands)

    assert hybrid_metrics.stage1_calls == 12
    assert hybrid_metrics.stage2_calls == 3
    assert hybrid_metrics.total_cost_usd < cloud_metrics.total_cost_usd
    assert hybrid_metrics.total_latency_ms < cloud_metrics.total_latency_ms

    # Second run on identical candidates hits SQLite content-hash cache at $0 cost
    rerun_metrics = hybrid_router.rank_candidates(cands)
    assert rerun_metrics.total_cost_usd == 0.0
    assert rerun_metrics.cache_hits == 15
