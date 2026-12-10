import json

from clipsmith.candidates.generator import generate_candidates, temporal_iou
from clipsmith.schemas.clip import ClipCandidate
from clipsmith.schemas.transcript import NormalizedTranscript, SentenceSpan, TopicSegment
from clipsmith.scoring.baseline_scorer import (
    HeuristicFallbackCompleter,
    score_candidate_with_retries,
)


class FlakyCompleter:
    """Returns invalid JSON on attempt 0, out-of-range score on attempt 1, and valid JSON on 2."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return "not valid json at all"
        if self.calls == 2:
            assert "failed JSON schema validation" in user_prompt
            return json.dumps(
                {
                    "hook_strength": 9,
                    "self_contained": 4,
                    "insight_density": 4,
                    "emotional_pull": 4,
                    "clean_boundaries": 4,
                    "rationale": "Out of range test",
                }
            )
        return json.dumps(
            {
                "hook_strength": 5,
                "self_contained": 4,
                "insight_density": 4,
                "emotional_pull": 4,
                "clean_boundaries": 5,
                "rationale": "Recovered after validation feedback.",
            }
        )


def test_candidate_generation_and_dedup() -> None:
    sentences = [
        SentenceSpan(
            sentence_id=i,
            text=f"Sentence number {i} explains a clear engineering concept.",
            start_sec=float(i * 12),
            end_sec=float((i + 1) * 12),
        )
        for i in range(10)
    ]
    transcript = NormalizedTranscript(
        source_id="test_src",
        title="Test Video",
        duration_sec=120.0,
        ingest_method="test",
        words=[],
        sentences=sentences,
        segments=[
            TopicSegment(
                segment_id=0,
                start_sec=0.0,
                end_sec=120.0,
                sentence_start_idx=0,
                sentence_end_idx=9,
                text=" ".join(s.text for s in sentences),
            )
        ],
    )
    cands = generate_candidates(transcript, min_sec=20.0, max_sec=60.0, iou_threshold=0.65)
    assert len(cands) >= 2
    for idx_a, a in enumerate(cands):
        assert 20.0 <= a.duration_sec <= 60.0
        for b in cands[idx_a + 1 :]:
            assert temporal_iou(a.start_sec, a.end_sec, b.start_sec, b.end_sec) < 0.65


def test_structured_output_retry_loop() -> None:
    cand = ClipCandidate(
        candidate_id="c1",
        source_id="src_test",
        segment_id=0,
        start_sec=10.0,
        end_sec=45.0,
        duration_sec=35.0,
        sentence_start_idx=0,
        sentence_end_idx=2,
        text="Why do database indexes fail at scale? Because random I/O dominates.",
    )
    flaky = FlakyCompleter()
    result = score_candidate_with_retries(
        cand, completer=flaky, model_name="mock-flaky", max_retries=2
    )
    assert result.retries_used == 2
    assert result.overall_score == 4.4


def test_heuristic_fallback_completer() -> None:
    cand = ClipCandidate(
        candidate_id="c2",
        source_id="src_test",
        segment_id=0,
        start_sec=0.0,
        end_sec=30.0,
        duration_sec=30.0,
        sentence_start_idx=0,
        sentence_end_idx=1,
        text="How do transformers attend to 100,000 tokens in 12ms? Let's break it down.",
    )
    res = score_candidate_with_retries(
        cand, completer=HeuristicFallbackCompleter(), model_name="heuristic"
    )
    assert 1.0 <= res.overall_score <= 5.0
