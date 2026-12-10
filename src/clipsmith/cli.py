import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from clipsmith.ingest.json3_parser import parse_json3_file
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


if __name__ == "__main__":
    app()
