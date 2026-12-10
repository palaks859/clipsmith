from clipsmith.schemas.clip import ClipCandidate
from clipsmith.schemas.transcript import NormalizedTranscript, SentenceSpan


def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0.0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0.0 else 0.0


def _windows_from_sentences(
    sentences: list[SentenceSpan],
    source_id: str,
    segment_id: int,
    min_sec: float,
    max_sec: float,
) -> list[ClipCandidate]:
    raw: list[ClipCandidate] = []
    n = len(sentences)
    for i in range(n):
        start_t = sentences[i].start_sec
        for j in range(i, n):
            end_t = sentences[j].end_sec
            dur = round(end_t - start_t, 3)
            if dur < min_sec:
                continue
            if dur > max_sec:
                break
            chunk = sentences[i : j + 1]
            text = " ".join(s.text for s in chunk).strip()
            raw.append(
                ClipCandidate(
                    candidate_id=f"{source_id}_seg{segment_id}_{i}_{j}",
                    source_id=source_id,
                    segment_id=segment_id,
                    start_sec=start_t,
                    end_sec=end_t,
                    duration_sec=dur,
                    sentence_start_idx=chunk[0].sentence_id,
                    sentence_end_idx=chunk[-1].sentence_id,
                    text=text,
                )
            )
    return raw


def deduplicate_candidates(
    candidates: list[ClipCandidate],
    iou_threshold: float = 0.65,
) -> list[ClipCandidate]:
    ranked = sorted(candidates, key=lambda c: (abs(c.duration_sec - 45.0), c.start_sec))
    kept: list[ClipCandidate] = []
    for cand in ranked:
        if any(
            temporal_iou(cand.start_sec, cand.end_sec, k.start_sec, k.end_sec) >= iou_threshold
            for k in kept
        ):
            continue
        kept.append(cand)
    return sorted(kept, key=lambda c: c.start_sec)


def generate_candidates(
    transcript: NormalizedTranscript,
    min_sec: float = 20.0,
    max_sec: float = 90.0,
    iou_threshold: float = 0.65,
    use_topic_segments: bool = True,
) -> list[ClipCandidate]:
    raw: list[ClipCandidate] = []
    if use_topic_segments and transcript.segments:
        for seg in transcript.segments:
            seg_sents = transcript.sentences[seg.sentence_start_idx : seg.sentence_end_idx + 1]
            raw.extend(
                _windows_from_sentences(
                    seg_sents,
                    source_id=transcript.source_id,
                    segment_id=seg.segment_id,
                    min_sec=min_sec,
                    max_sec=max_sec,
                )
            )
    if not raw and transcript.sentences:
        raw.extend(
            _windows_from_sentences(
                transcript.sentences,
                source_id=transcript.source_id,
                segment_id=0,
                min_sec=min_sec,
                max_sec=max_sec,
            )
        )
    return deduplicate_candidates(raw, iou_threshold=iou_threshold)
