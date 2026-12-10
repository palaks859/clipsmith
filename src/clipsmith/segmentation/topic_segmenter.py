from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from clipsmith.schemas.transcript import SentenceSpan, TopicSegment


class TextEmbedder(Protocol):
    def encode(self, texts: list[str]) -> NDArray[np.float32]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def _cosine_sim(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def segment_topics(
    sentences: list[SentenceSpan],
    embedder: TextEmbedder,
    window_size: int = 3,
    min_segment_sec: float = 35.0,
    std_threshold_factor: float = 0.75,
) -> list[TopicSegment]:
    if not sentences:
        return []
    if len(sentences) <= window_size * 2:
        return [
            TopicSegment(
                segment_id=0,
                start_sec=sentences[0].start_sec,
                end_sec=sentences[-1].end_sec,
                sentence_start_idx=0,
                sentence_end_idx=len(sentences) - 1,
                text=" ".join(s.text for s in sentences),
            )
        ]

    texts = [s.text for s in sentences]
    embeddings = embedder.encode(texts)

    # Compute smoothed window similarity between left [i-w:i] and right [i:i+w]
    sims: list[tuple[int, float]] = []
    for idx in range(window_size, len(sentences) - window_size + 1):
        left_vec = np.mean(embeddings[idx - window_size : idx], axis=0)
        right_vec = np.mean(embeddings[idx : idx + window_size], axis=0)
        sims.append((idx, _cosine_sim(left_vec, right_vec)))

    sim_values = np.array([val for _, val in sims], dtype=np.float32)
    cutoff = float(np.mean(sim_values) - std_threshold_factor * np.std(sim_values))

    split_indices: list[int] = [0]
    for pos, (sent_idx, sim) in enumerate(sims):
        prev_sim = sims[pos - 1][1] if pos > 0 else 1.0
        next_sim = sims[pos + 1][1] if pos + 1 < len(sims) else 1.0
        is_local_min = sim <= prev_sim and sim <= next_sim
        if is_local_min and sim < cutoff:
            last_split = split_indices[-1]
            span_sec = sentences[sent_idx - 1].end_sec - sentences[last_split].start_sec
            if span_sec >= min_segment_sec:
                split_indices.append(sent_idx)

    segments: list[TopicSegment] = []
    for seg_i, start_idx in enumerate(split_indices):
        end_idx = (
            split_indices[seg_i + 1] - 1 if seg_i + 1 < len(split_indices) else len(sentences) - 1
        )
        if end_idx < start_idx:
            continue
        # Merge trailing tiny tail into the previous segment
        tail_dur = sentences[end_idx].end_sec - sentences[start_idx].start_sec
        if segments and seg_i == len(split_indices) - 1 and tail_dur < min_segment_sec * 0.6:
            prev = segments[-1]
            merged_sentences = sentences[prev.sentence_start_idx : end_idx + 1]
            segments[-1] = TopicSegment(
                segment_id=prev.segment_id,
                start_sec=prev.start_sec,
                end_sec=sentences[end_idx].end_sec,
                sentence_start_idx=prev.sentence_start_idx,
                sentence_end_idx=end_idx,
                text=" ".join(s.text for s in merged_sentences),
            )
            continue

        chunk = sentences[start_idx : end_idx + 1]
        segments.append(
            TopicSegment(
                segment_id=len(segments),
                start_sec=chunk[0].start_sec,
                end_sec=chunk[-1].end_sec,
                sentence_start_idx=start_idx,
                sentence_end_idx=end_idx,
                text=" ".join(s.text for s in chunk),
            )
        )

    return segments
