from pathlib import Path

from clipsmith.evals.benchmark import run_corpus_benchmark, save_benchmark_markdown
from clipsmith.llm_runtime.models import ModelPricing
from clipsmith.llm_runtime.providers import SimulatedProvider
from clipsmith.schemas.transcript import NormalizedTranscript, SentenceSpan, TopicSegment


def test_corpus_benchmark_end_to_end(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)

    for idx in range(2):
        sents = [
            SentenceSpan(
                sentence_id=i,
                text=f"Source {idx} sentence {i} demonstrates 42% faster execution in production.",
                start_sec=float(i * 15),
                end_sec=float((i + 1) * 15),
            )
            for i in range(6)
        ]
        tr = NormalizedTranscript(
            source_id=f"src_0{idx}",
            title=f"Sample Talk {idx}",
            duration_sec=90.0,
            ingest_method="test",
            words=[],
            sentences=sents,
            segments=[
                TopicSegment(
                    segment_id=0,
                    start_sec=0.0,
                    end_sec=90.0,
                    sentence_start_idx=0,
                    sentence_end_idx=5,
                    text=" ".join(s.text for s in sents),
                )
            ],
        )
        (proc_dir / f"src_0{idx}.json").write_text(tr.model_dump_json(), encoding="utf-8")

    local_sim = SimulatedProvider(
        provider_name="ollama_sim",
        model_name="llama3.2",
        pricing=ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
        simulated_latency_ms=10.0,
    )
    cloud_sim = SimulatedProvider(
        provider_name="cloud_sim",
        model_name="gpt-4o-mini",
        pricing=ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
        simulated_latency_ms=150.0,
        quality_boost=1,
    )

    report = run_corpus_benchmark(
        processed_dir=proc_dir,
        local_provider=local_sim,
        cloud_provider=cloud_sim,
        work_dir=tmp_path / "work",
        max_candidates_per_source=10,
    )
    assert report.sources_count == 2
    assert report.cost_savings_hybrid_vs_cloud_pct > 50.0
    assert report.grounding_verified_rate_pct == 100.0

    md_path = tmp_path / "bench.md"
    save_benchmark_markdown(report, md_path)
    assert md_path.exists()
