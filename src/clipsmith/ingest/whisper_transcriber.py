from pathlib import Path
from typing import Any

from clipsmith.ingest.json3_parser import build_sentences
from clipsmith.schemas.transcript import NormalizedTranscript, WordTiming


def transcribe_audio_file(
    audio_path: Path,
    source_id: str,
    title: str,
    model_size: str = "base.en",
) -> NormalizedTranscript:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install with: uv pip install -e '.[whisper]'"
        ) from exc

    model: Any = WhisperModel(model_size, device="auto", compute_type="int8")
    segments_iter, info = model.transcribe(str(audio_path), word_timestamps=True, vad_filter=True)

    words: list[WordTiming] = []
    for seg in segments_iter:
        for w in seg.words or []:
            tok = str(w.word).strip()
            if tok:
                words.append(
                    WordTiming(
                        word=tok,
                        start_sec=round(float(w.start), 3),
                        end_sec=round(float(w.end), 3),
                        probability=round(float(getattr(w, "probability", 1.0)), 3),
                    )
                )

    sentences = build_sentences(words)
    duration = float(getattr(info, "duration", 0.0)) or (words[-1].end_sec if words else 0.0)
    return NormalizedTranscript(
        source_id=source_id,
        title=title,
        duration_sec=duration,
        ingest_method=f"faster_whisper:{model_size}",
        words=words,
        sentences=sentences,
    )
