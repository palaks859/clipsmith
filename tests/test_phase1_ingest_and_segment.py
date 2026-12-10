from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from clipsmith.ingest.json3_parser import (
    build_sentences,
    extract_words_from_json3,
    parse_json3_file,
)
from clipsmith.schemas.transcript import WordTiming
from clipsmith.segmentation.topic_segmenter import segment_topics


class MockTopicEmbedder:
    """Deterministic orthogonal embedder: assigns distinct basis vectors per topic keyword."""

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "database" in low or "sql" in low or "index" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "kubernetes" in low or "docker" in low or "container" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def test_json3_extraction_and_sentence_boundaries() -> None:
    sample_json3 = {
        "events": [
            {
                "tStartMs": 1000,
                "dDurationMs": 3000,
                "segs": [
                    {"utf8": "Databases ", "tOffsetMs": 0},
                    {"utf8": "need ", "tOffsetMs": 800},
                    {"utf8": "indexes.", "tOffsetMs": 1500},
                ],
            },
            {
                "tStartMs": 4500,
                "dDurationMs": 2500,
                "segs": [{"utf8": "[Applause] Queries run faster!", "tOffsetMs": 0}],
            },
        ]
    }
    words = extract_words_from_json3(sample_json3)
    assert [w.word for w in words] == ["Databases", "need", "indexes.", "Queries", "run", "faster!"]
    sentences = build_sentences(words)
    assert len(sentences) == 2
    assert sentences[0].start_sec == 1.0
    assert sentences[0].end_sec == 4.0
    assert sentences[1].start_sec == 4.5


def test_topic_segmentation_snaps_to_sentence_ends() -> None:
    words: list[WordTiming] = []
    t = 0.0
    topics = [
        "Database indexes speed up SQL query execution significantly.",
        "Kubernetes orchestrates Docker containers across cloud nodes.",
        "Neural networks optimize weights via gradient descent.",
    ]
    for topic_sentence in topics:
        for _ in range(6):
            for tok in topic_sentence.split():
                words.append(WordTiming(word=tok, start_sec=round(t, 2), end_sec=round(t + 0.8, 2)))
                t += 1.0

    sentences = build_sentences(words)
    segments = segment_topics(
        sentences,
        embedder=MockTopicEmbedder(),
        window_size=2,
        min_segment_sec=20.0,
        std_threshold_factor=0.3,
    )

    assert len(segments) >= 2
    sentence_starts = {s.start_sec for s in sentences}
    sentence_ends = {s.end_sec for s in sentences}
    for seg in segments:
        assert seg.start_sec in sentence_starts
        assert seg.end_sec in sentence_ends
        assert seg.end_sec > seg.start_sec


def test_real_source_parses_cleanly() -> None:
    sample_path = Path("data/raw_transcripts/src_11.en.json3")
    if sample_path.exists():
        transcript = parse_json3_file(sample_path, source_id="src_11", title="SQL Injection")
        assert len(transcript.words) > 100
        assert len(transcript.sentences) > 10
