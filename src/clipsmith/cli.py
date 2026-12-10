import json
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from clipsmith.candidates.generator import generate_candidates
from clipsmith.ingest.json3_parser import parse_json3_file
from clipsmith.schemas.clip import ScoredClip
from clipsmith.schemas.transcript import NormalizedTranscript
from clipsmith.scoring.baseline_scorer import (
    HeuristicFallbackCompleter,
    OllamaCompleter,
    TextCompleter,
    score_candidate_with_retries,
)
from clipsmith.segmentation.topic_segmenter import SentenceTransformerEmbedder, segment_topics

app = typer.Typer(help="ClipSmith CLI: ingest, segment, score, and export video clips.")
console = Console()


@app.callback()
def main() -> None:
    """ClipSmith command-line interface."""


@app.command("ingest-all")
def ingest_all(
    sources_file: Annotated[Path, typer.Option(help="Path to sources.json")] = Path(
        "data/sources.json"
    ),
    raw_dir: Annotated[Path, typer.Option(help="Raw transcripts directory")] = Path(
        "data/raw_transcripts"
    ),
    out_dir: Annotated[Path, typer.Option(help="Output directory")] = Path(
        "data/processed_transcripts"
    ),
) -> None:
    """Parse all fetched transcripts into normalized JSON with semantic topic segments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(sources_file.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()

    table = Table(title="Phase 1 Ingestion & Topic Segmentation Summary")
    table.add_column("Source ID")
    table.add_column("Words", justify="right")
    table.add_column("Sentences", justify="right")
    table.add_column("Topic Segments", justify="right")
    table.add_column("Duration (s)", justify="right")

    for item in payload["sources"]:
        src_id = str(item["id"])
        json3_path = raw_dir / f"{src_id}.en.json3"
        meta_path = raw_dir / f"{src_id}.meta.json"
        if not json3_path.exists():
            console.print(f"[yellow]Skipping {src_id}: missing {json3_path}[/yellow]")
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        transcript = parse_json3_file(
            json3_path=json3_path,
            source_id=src_id,
            title=str(meta.get("title") or item["title"]),
            duration_sec=meta.get("duration"),
        )
        transcript.segments = segment_topics(transcript.sentences, embedder=embedder)

        out_path = out_dir / f"{src_id}.json"
        out_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

        table.add_row(
            src_id,
            str(len(transcript.words)),
            str(len(transcript.sentences)),
            str(len(transcript.segments)),
            f"{transcript.duration_sec:.1f}",
        )

    console.print(table)


def _resolve_completer(model: str, allow_fallback: bool) -> tuple[TextCompleter, str]:
    try:
        probe = httpx.post(
            "http://localhost:11434/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [{"role": "user", "content": "ping"}],
                "options": {"num_predict": 1},
            },
            timeout=5.0,
        )
        if probe.status_code == 200:
            return OllamaCompleter(model=model), f"ollama/{model}"
    except httpx.HTTPError:
        pass
    if allow_fallback:
        console.print(
            "[yellow]Ollama model unavailable/error; using heuristic fallback scorer.[/yellow]"
        )
        return HeuristicFallbackCompleter(), "heuristic-baseline"
    raise typer.BadParameter(f"Ollama model '{model}' is not responding on http://localhost:11434")


@app.command("baseline")
def baseline(
    source_id: Annotated[str, typer.Option(help="Source ID (e.g., src_08)")] = "src_08",
    processed_dir: Annotated[Path, typer.Option(help="Processed transcripts dir")] = Path(
        "data/processed_transcripts"
    ),
    out_dir: Annotated[Path, typer.Option(help="Baseline results dir")] = Path(
        "data/baseline_results"
    ),
    model: Annotated[str, typer.Option(help="Ollama model name")] = "llama3.2",
    max_candidates: Annotated[int, typer.Option(help="Max candidates to score")] = 25,
    allow_fallback: Annotated[bool, typer.Option(help="Fallback if Ollama offline")] = True,
) -> None:
    """Generate candidates, score with single model + Pydantic retries, and print top 5 clips."""
    transcript_path = processed_dir / f"{source_id}.json"
    if not transcript_path.exists():
        raise typer.BadParameter(f"Transcript not found: {transcript_path}. Run ingest-all first.")

    transcript = NormalizedTranscript.model_validate_json(
        transcript_path.read_text(encoding="utf-8")
    )
    candidates = generate_candidates(transcript)[:max_candidates]
    completer, active_model = _resolve_completer(model=model, allow_fallback=allow_fallback)

    scored: list[ScoredClip] = []
    for cand in candidates:
        scored.append(
            score_candidate_with_retries(cand, completer=completer, model_name=active_model)
        )

    ranked = sorted(scored, key=lambda s: s.overall_score, reverse=True)
    top5 = ranked[:5]

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{source_id}_baseline.json"
    report = {
        "source_id": source_id,
        "title": transcript.title,
        "model": active_model,
        "total_candidates_scored": len(scored),
        "mean_overall_score": round(sum(s.overall_score for s in scored) / max(len(scored), 1), 3),
        "total_latency_ms": round(sum(s.latency_ms for s in scored), 2),
        "total_retries": sum(s.retries_used for s in scored),
        "top_5": [s.model_dump() for s in top5],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    table = Table(title=f"Top 5 Baseline Clips — {source_id} ({active_model})")
    table.add_column("Rank", justify="right")
    table.add_column("Window (s)")
    table.add_column("Score", justify="right")
    table.add_column("Preview")
    table.add_column("Rationale")

    for idx, item in enumerate(top5, start=1):
        c = item.candidate
        preview = (c.text[:75] + "...") if len(c.text) > 75 else c.text
        table.add_row(
            str(idx),
            f"{c.start_sec:.1f}–{c.end_sec:.1f} ({c.duration_sec:.0f}s)",
            f"{item.overall_score:.2f}",
            preview,
            item.score.rationale,
        )

    console.print(table)
    console.print(f"[green]Saved baseline report to {report_path}[/green]")


if __name__ == "__main__":
    app()
