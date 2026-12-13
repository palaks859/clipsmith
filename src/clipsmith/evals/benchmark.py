from pathlib import Path

from pydantic import BaseModel

from clipsmith.candidates.generator import generate_candidates
from clipsmith.copywriter.critic_loop import GroundedCopySimulator, generate_verified_clip_package
from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.providers import LLMProvider
from clipsmith.llm_runtime.storage import TelemetryStore
from clipsmith.routing.hybrid_router import HybridClipRouter, RoutingPolicy
from clipsmith.schemas.transcript import NormalizedTranscript


class PolicyEvalSummary(BaseModel):
    mode: str
    sources_evaluated: int
    total_candidates: int
    total_stage1_calls: int
    total_stage2_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    mean_latency_ms: float
    total_cost_usd: float
    mean_top1_score: float
    top3_overlap_vs_cloud: float


class FullBenchmarkReport(BaseModel):
    sources_count: int
    policies: list[PolicyEvalSummary]
    cost_savings_hybrid_vs_cloud_pct: float
    latency_reduction_hybrid_vs_cloud_pct: float
    grounding_verified_rate_pct: float


def run_corpus_benchmark(
    processed_dir: Path,
    local_provider: LLMProvider,
    cloud_provider: LLMProvider,
    work_dir: Path,
    max_candidates_per_source: int = 15,
) -> FullBenchmarkReport:
    transcript_files = sorted(processed_dir.glob("src_*.json"))
    if not transcript_files:
        raise FileNotFoundError(f"No processed transcripts found in {processed_dir}")

    transcripts = [
        NormalizedTranscript.model_validate_json(p.read_text(encoding="utf-8"))
        for p in transcript_files
    ]

    mode_stats: dict[str, dict[str, float | int]] = {}
    top3_ids_by_mode: dict[str, dict[str, set[str]]] = {}
    verified_clips = 0
    total_checked_clips = 0

    for mode in ("local-only", "cloud-only", "hybrid"):
        store = TelemetryStore(db_path=work_dir / f"eval_{mode.replace('-', '_')}.db")
        client = UnifiedLLMClient(store=store, use_cache=True)
        router = HybridClipRouter(
            local_provider=local_provider,
            cloud_provider=cloud_provider,
            client=client,
            policy=RoutingPolicy(mode=mode, stage1_keep_ratio=0.30, max_run_budget_usd=1.0),
        )

        cands_sum = 0
        s1_sum = 0
        s2_sum = 0
        p_tok_sum = 0
        c_tok_sum = 0
        lat_sum = 0.0
        cost_sum = 0.0
        top1_scores: list[float] = []
        top3_ids_by_mode[mode] = {}

        for tr in transcripts:
            cands = generate_candidates(tr)[:max_candidates_per_source]
            if not cands:
                continue
            metrics = router.rank_candidates(cands)
            cands_sum += metrics.candidates_total
            s1_sum += metrics.stage1_calls
            s2_sum += metrics.stage2_calls
            p_tok_sum += metrics.prompt_tokens
            c_tok_sum += metrics.completion_tokens
            lat_sum += metrics.total_latency_ms
            cost_sum += metrics.total_cost_usd
            top1_scores.append(metrics.top_clips[0].overall_score if metrics.top_clips else 0.0)
            top3_ids_by_mode[mode][tr.source_id] = {
                clip.candidate.candidate_id for clip in metrics.top_clips[:3]
            }

            if mode == "hybrid" and metrics.top_clips:
                sim = GroundedCopySimulator(inject_hallucination_once=False)
                for idx, sc in enumerate(metrics.top_clips[:2], start=1):
                    pkg = generate_verified_clip_package(
                        rank=idx,
                        scored_clip=sc,
                        writer_provider=sim,
                        critic_provider=sim,
                        client=client,
                        run_id=metrics.run_id,
                    )
                    total_checked_clips += 1
                    if pkg.verification_status == "verified":
                        verified_clips += 1

        n_src = max(len(top1_scores), 1)
        mode_stats[mode] = {
            "sources_evaluated": len(top1_scores),
            "total_candidates": cands_sum,
            "total_stage1_calls": s1_sum,
            "total_stage2_calls": s2_sum,
            "total_prompt_tokens": p_tok_sum,
            "total_completion_tokens": c_tok_sum,
            "mean_latency_ms": round(lat_sum / n_src, 2),
            "total_cost_usd": round(cost_sum, 6),
            "mean_top1_score": round(sum(top1_scores) / n_src, 3),
        }

    cloud_top3 = top3_ids_by_mode.get("cloud-only", {})
    policies: list[PolicyEvalSummary] = []
    for mode in ("local-only", "cloud-only", "hybrid"):
        overlaps: list[float] = []
        for src_id, ref_set in cloud_top3.items():
            cand_set = top3_ids_by_mode[mode].get(src_id, set())
            if ref_set:
                overlaps.append(len(ref_set & cand_set) / len(ref_set))
        st = mode_stats[mode]
        policies.append(
            PolicyEvalSummary(
                mode=mode,
                sources_evaluated=int(st["sources_evaluated"]),
                total_candidates=int(st["total_candidates"]),
                total_stage1_calls=int(st["total_stage1_calls"]),
                total_stage2_calls=int(st["total_stage2_calls"]),
                total_prompt_tokens=int(st["total_prompt_tokens"]),
                total_completion_tokens=int(st["total_completion_tokens"]),
                mean_latency_ms=float(st["mean_latency_ms"]),
                total_cost_usd=float(st["total_cost_usd"]),
                mean_top1_score=float(st["mean_top1_score"]),
                top3_overlap_vs_cloud=round(sum(overlaps) / max(len(overlaps), 1), 3),
            )
        )

    cloud_cost = float(mode_stats["cloud-only"]["total_cost_usd"])
    hybrid_cost = float(mode_stats["hybrid"]["total_cost_usd"])
    cost_savings = ((cloud_cost - hybrid_cost) / cloud_cost * 100.0) if cloud_cost > 0 else 0.0

    cloud_lat = float(mode_stats["cloud-only"]["mean_latency_ms"])
    hybrid_lat = float(mode_stats["hybrid"]["mean_latency_ms"])
    lat_reduction = ((cloud_lat - hybrid_lat) / cloud_lat * 100.0) if cloud_lat > 0 else 0.0

    grounding_rate = (
        (verified_clips / total_checked_clips * 100.0) if total_checked_clips > 0 else 100.0
    )

    return FullBenchmarkReport(
        sources_count=len(transcripts),
        policies=policies,
        cost_savings_hybrid_vs_cloud_pct=round(cost_savings, 2),
        latency_reduction_hybrid_vs_cloud_pct=round(lat_reduction, 2),
        grounding_verified_rate_pct=round(grounding_rate, 2),
    )


def save_benchmark_markdown(report: FullBenchmarkReport, out_path: Path) -> None:
    lat_pct = report.latency_reduction_hybrid_vs_cloud_pct
    cost_pct = report.cost_savings_hybrid_vs_cloud_pct
    evaluated_count = (
        report.policies[0].sources_evaluated if report.policies else report.sources_count
    )
    lines = [
        "### ClipSmith Multi-Source Evaluation Benchmark",
        "",
        f"- **Sources:** {report.sources_count} loaded, {evaluated_count} evaluated",
        f"- **Hybrid vs. Cloud-Only Estimated Cloud Spend Reduction:** {cost_pct:.1f}%",
        (
            f"- **Hybrid vs. Cloud-Only Wall-Clock Latency Reduction "
            f"(incl. 3.2s pacing):** {lat_pct:.1f}%"
        ),
        (
            f"- **Grounding Verification Pass Rate "
            f"(simulated critic, not live):** {report.grounding_verified_rate_pct:.1f}%"
        ),
        "",
        (
            "| Mode | Stage 1 | Stage 2 | Mean Top-1 | Top-3 Overlap "
            "| Mean Wall Latency (ms) | Est. Cost @ $0.15/$0.60 per 1M tok (USD) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in report.policies:
        lines.append(
            f"| {p.mode} | {p.total_stage1_calls} | {p.total_stage2_calls} | "
            f"{p.mean_top1_score:.2f} | {p.top3_overlap_vs_cloud:.2f} | "
            f"{p.mean_latency_ms:.1f} | ${p.total_cost_usd:.6f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
