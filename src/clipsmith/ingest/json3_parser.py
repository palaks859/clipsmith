import json
import re
from pathlib import Path
from typing import Any

from clipsmith.schemas.transcript import NormalizedTranscript, SentenceSpan, WordTiming

_NOISE_RE = re.compile(r"\[.*?\]|\(.*?\)")
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"']?$")


def clean_token(raw: str) -> str:
    text = raw.replace("\n", " ").strip()
    text = _NOISE_RE.sub("", text).strip()
    return re.sub(r"\s+", " ", text)


def extract_words_from_json3(payload: dict[str, Any]) -> list[WordTiming]:
    events: list[dict[str, Any]] = payload.get("events", [])
    words: list[WordTiming] = []

    for idx, event in enumerate(events):
        segs = event.get("segs")
        if not segs or "tStartMs" not in event:
            continue

        base_ms = int(event["tStartMs"])
        dur_ms = int(event.get("dDurationMs", 0))
        next_start_ms = (
            int(events[idx + 1]["tStartMs"])
            if idx + 1 < len(events) and "tStartMs" in events[idx + 1]
            else base_ms + max(dur_ms, 500)
        )
        event_end_ms = min(base_ms + max(dur_ms, 200), max(base_ms + 200, next_start_ms))

        seg_items: list[tuple[str, int]] = []
        for seg in segs:
            txt = clean_token(str(seg.get("utf8", "")))
            if not txt:
                continue
            offset = int(seg.get("tOffsetMs", 0))
            seg_items.append((txt, base_ms + offset))

        for s_idx, (txt, w_start_ms) in enumerate(seg_items):
            w_end_ms = seg_items[s_idx + 1][1] if s_idx + 1 < len(seg_items) else event_end_ms
            if w_end_ms < w_start_ms:
                w_end_ms = w_start_ms + 100

            sub_tokens = txt.split()
            if len(sub_tokens) == 1:
                words.append(
                    WordTiming(
                        word=sub_tokens[0],
                        start_sec=round(w_start_ms / 1000.0, 3),
                        end_sec=round(w_end_ms / 1000.0, 3),
                    )
                )
            else:
                span_ms = max(w_end_ms - w_start_ms, len(sub_tokens) * 60)
                step = span_ms / len(sub_tokens)
                for t_i, tok in enumerate(sub_tokens):
                    t0 = w_start_ms + t_i * step
                    t1 = w_start_ms + (t_i + 1) * step
                    words.append(
                        WordTiming(
                            word=tok,
                            start_sec=round(t0 / 1000.0, 3),
                            end_sec=round(t1 / 1000.0, 3),
                        )
                    )
    return words


def build_sentences(
    words: list[WordTiming], max_unpunctuated_words: int = 22
) -> list[SentenceSpan]:
    if not words:
        return []

    sentences: list[SentenceSpan] = []
    buf: list[WordTiming] = []

    for i, w in enumerate(words):
        buf.append(w)
        has_punct = bool(_SENTENCE_END_RE.search(w.word))
        pause_gap = (words[i + 1].start_sec - w.end_sec) >= 1.1 if i + 1 < len(words) else True
        too_long = len(buf) >= max_unpunctuated_words and (
            pause_gap or (i + 1 < len(words) and (words[i + 1].start_sec - w.end_sec) >= 0.45)
        )
        hard_cap = len(buf) >= 35

        if (
            has_punct
            or (pause_gap and len(buf) >= 5)
            or too_long
            or hard_cap
            or i == len(words) - 1
        ):
            text = " ".join(item.word for item in buf).strip()
            if text:
                sentences.append(
                    SentenceSpan(
                        sentence_id=len(sentences),
                        text=text,
                        start_sec=buf[0].start_sec,
                        end_sec=buf[-1].end_sec,
                        words=list(buf),
                    )
                )
            buf.clear()

    return sentences


def parse_json3_file(
    json3_path: Path,
    source_id: str,
    title: str,
    duration_sec: float | None = None,
) -> NormalizedTranscript:
    payload = json.loads(json3_path.read_text(encoding="utf-8"))
    words = extract_words_from_json3(payload)
    sentences = build_sentences(words)
    inferred_dur = words[-1].end_sec if words else 0.0
    return NormalizedTranscript(
        source_id=source_id,
        title=title,
        duration_sec=float(duration_sec) if duration_sec else inferred_dur,
        ingest_method="youtube_json3",
        words=words,
        sentences=sentences,
    )
