from pathlib import Path

from clipsmith.copywriter.critic_loop import (
    GroundedCopySimulator,
    build_clip_srt,
    generate_verified_clip_package,
)
from clipsmith.export.exporter import export_verified_pack
from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.storage import TelemetryStore
from clipsmith.schemas.clip import ClipCandidate, ClipRubricScore, ScoredClip
from clipsmith.schemas.transcript import NormalizedTranscript, SentenceSpan


def test_critic_catches_hallucination_and_revises(tmp_path: Path) -> None:
    store = TelemetryStore(db_path=tmp_path / "phase4.db")
    client = UnifiedLLMClient(store=store, use_cache=False)

    cand = ClipCandidate(
        candidate_id="c_halluc",
        source_id="src_test",
        segment_id=0,
        start_sec=10.0,
        end_sec=40.0,
        duration_sec=30.0,
        sentence_start_idx=0,
        sentence_end_idx=1,
        text="Neural networks learn weights using gradient descent. Each layer transforms features.",
    )
    scored = ScoredClip(
        candidate=cand,
        score=ClipRubricScore(
            hook_strength=4,
            self_contained=4,
            insight_density=4,
            emotional_pull=4,
            clean_boundaries=5,
            rationale="Clear foundational explanation.",
        ),
        overall_score=4.2,
        model_name="cloud_sim/gpt-4o-mini",
        latency_ms=15.0,
        retries_used=0,
    )

    sim = GroundedCopySimulator(inject_hallucination_once=True)
    pkg = generate_verified_clip_package(
        rank=1,
        scored_clip=scored,
        writer_provider=sim,
        critic_provider=sim,
        client=client,
        run_id="run_test_1",
        max_revisions=2,
    )
    assert pkg.revision_rounds_used == 1
    assert pkg.verification_status == "verified"
    assert "999%" not in pkg.copy_draft.linkedin_post


def test_srt_and_pack_export(tmp_path: Path) -> None:
    sents = [
        SentenceSpan(sentence_id=0, text="First sentence here.", start_sec=10.0, end_sec=22.5),
        SentenceSpan(sentence_id=1, text="Second sentence ends.", start_sec=22.5, end_sec=35.0),
    ]
    transcript = NormalizedTranscript(
        source_id="src_exp",
        title="Export Test",
        duration_sec=40.0,
        ingest_method="test",
        words=[],
        sentences=sents,
        segments=[],
    )
    cand = ClipCandidate(
        candidate_id="c_exp",
        source_id="src_exp",
        segment_id=0,
        start_sec=10.0,
        end_sec=35.0,
        duration_sec=25.0,
        sentence_start_idx=0,
        sentence_end_idx=1,
        text="First sentence here. Second sentence ends.",
    )
    srt = build_clip_srt(cand, sents)
    assert "00:00:00,000 --> 00:00:12,500" in srt
    assert "00:00:12,500 --> 00:00:25,000" in srt

    store = TelemetryStore(db_path=tmp_path / "exp.db")
    client = UnifiedLLMClient(store=store)
    sim = GroundedCopySimulator(inject_hallucination_once=False)
    scored = ScoredClip(
        candidate=cand,
        score=ClipRubricScore(
            hook_strength=4,
            self_contained=4,
            insight_density=4,
            emotional_pull=4,
            clean_boundaries=5,
            rationale="Clean boundaries.",
        ),
        overall_score=4.2,
        model_name="sim",
        latency_ms=5.0,
    )
    pkg = generate_verified_clip_package(1, scored, sim, sim, client, "run_exp")
    out_dir = export_verified_pack(transcript, [pkg], out_root=tmp_path / "exports")
    assert (out_dir / "clips_pack.json").exists()
    assert (out_dir / "clips_pack.md").exists()
    assert (out_dir / "clip_01_c_exp.srt").exists()
