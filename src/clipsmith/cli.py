import json
import os
from datetime import UTC
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from clipsmith.candidates.generator import generate_candidates
from clipsmith.copywriter.critic_loop import GroundedCopySimulator, generate_verified_clip_package
from clipsmith.evals.benchmark import run_corpus_benchmark, save_benchmark_markdown
from clipsmith.export.exporter import export_verified_pack
from clipsmith.ingest.json3_parser import parse_json3_file
from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.models import ModelPricing
from clipsmith.llm_runtime.providers import (
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleCloudProvider,
    SimulatedProvider,
)
from clipsmith.llm_runtime.storage import TelemetryStore
from clipsmith.routing.hybrid_router import HybridClipRouter, RoutingPolicy
from clipsmith.schemas.clip import ScoredClip
from clipsmith.schemas.copy_pack import VerifiedClipPackage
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
            timeout=20.0,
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
    model: Annotated[str, typer.Option(help="Ollama model name")] = "llama3.2:1b",
    max_candidates: Annotated[int, typer.Option(help="Max candidates to score")] = 25,
    allow_fallback: Annotated[
        bool, typer.Option(help="Allow heuristic fallback if Ollama offline")
    ] = False,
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

    table = Table(title=f"Top 5 Baseline Clips â€” {source_id} ({active_model})")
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
            f"{c.start_sec:.1f}â€“{c.end_sec:.1f} ({c.duration_sec:.0f}s)",
            f"{item.overall_score:.2f}",
            preview,
            item.score.rationale,
        )

    console.print(table)
    console.print(f"[green]Saved baseline report to {report_path}[/green]")


def _build_providers(
    local_model: str, cloud_model: str, simulate: bool = False
) -> tuple[LLMProvider, LLMProvider]:
    if simulate:
        console.print(
            f"[bold yellow][MODE: SIMULATED][/bold yellow] Using offline simulators "
            f"(ollama_sim/{local_model}, cloud_sim/{cloud_model})"
        )
        return (
            SimulatedProvider(
                provider_name="ollama_sim",
                model_name=local_model,
                pricing=ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
                simulated_latency_ms=14.0,
            ),
            SimulatedProvider(
                provider_name="cloud_sim",
                model_name=cloud_model,
                pricing=ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
                simulated_latency_ms=165.0,
                quality_boost=1,
            ),
        )

    try:
        probe = httpx.post(
            "http://localhost:11434/api/chat",
            json={
                "model": local_model,
                "stream": False,
                "messages": [{"role": "user", "content": "ping"}],
                "options": {"num_predict": 1},
            },
            timeout=20.0,
        )
        if probe.status_code != 200:
            raise RuntimeError(f"Ollama returned status {probe.status_code}")
    except Exception as exc:
        raise typer.BadParameter(
            f"Live Ollama ({local_model}) is not responding on localhost:11434 ({exc}). "
            "Start Ollama or pass --simulate explicitly."
        ) from exc

    local_prov: LLMProvider = OllamaProvider(model_name=local_model)
    if os.getenv("CLIPSMITH_CLOUD_API_KEY"):
        cloud_prov: LLMProvider = OpenAICompatibleCloudProvider(model_name=cloud_model)
        console.print(
            f"[bold green][MODE: LIVE][/bold green] Stage 1: ollama/{local_model} | "
            f"Stage 2: cloud/{cloud_model}"
        )
    else:
        cloud_prov = OllamaProvider(model_name=local_model)
        console.print(
            f"[bold green][MODE: LIVE (LOCAL-ONLY)][/bold green] Stage 1 & 2: ollama/{local_model} "
            "(set CLIPSMITH_CLOUD_API_KEY for cloud Stage 2)"
        )
    return local_prov, cloud_prov


@app.command("route-compare")
def route_compare(
    source_id: Annotated[str, typer.Option(help="Source ID (e.g., src_08)")] = "src_08",
    processed_dir: Annotated[Path, typer.Option(help="Processed transcripts dir")] = Path(
        "data/processed_transcripts"
    ),
    out_dir: Annotated[Path, typer.Option(help="Router reports dir")] = Path("data/router_reports"),
    max_candidates: Annotated[int, typer.Option(help="Max candidates to evaluate")] = 20,
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Use offline simulators instead of live models")
    ] = False,
) -> None:
    """Compare local-only, cloud-only, and two-stage hybrid routing with SQLite cost tracking."""
    transcript_path = processed_dir / f"{source_id}.json"
    if not transcript_path.exists():
        raise typer.BadParameter(f"Transcript not found: {transcript_path}. Run ingest-all first.")

    transcript = NormalizedTranscript.model_validate_json(
        transcript_path.read_text(encoding="utf-8")
    )
    candidates = generate_candidates(transcript)[:max_candidates]
    local_prov, cloud_prov = _build_providers(
        local_model="llama3.2:1b", cloud_model="gpt-4o-mini", simulate=simulate
    )

    table = Table(
        title=f"Phase 3 Routing Comparison â€” {source_id} ({len(candidates)} candidates)"
    )
    table.add_column("Mode")
    table.add_column("Stage 1 Calls", justify="right")
    table.add_column("Stage 2 Calls", justify="right")
    table.add_column("Tokens (P/C)", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Cost (USD)", justify="right")
    table.add_column("Top Score", justify="right")

    summaries: dict[str, object] = {}
    for mode in ("local-only", "cloud-only", "hybrid"):
        store = TelemetryStore(db_path=Path(f"data/clipsmith_{mode.replace('-', '_')}.db"))
        client = UnifiedLLMClient(store=store, use_cache=True)
        router = HybridClipRouter(
            local_provider=local_prov,
            cloud_provider=cloud_prov,
            client=client,
            policy=RoutingPolicy(mode=mode, stage1_keep_ratio=0.30, max_run_budget_usd=0.25),
        )
        metrics = router.rank_candidates(candidates)
        summaries[mode] = metrics.model_dump()
        top_score = metrics.top_clips[0].overall_score if metrics.top_clips else 0.0
        table.add_row(
            mode,
            str(metrics.stage1_calls),
            str(metrics.stage2_calls),
            f"{metrics.prompt_tokens}/{metrics.completion_tokens}",
            f"{metrics.total_latency_ms:.1f}",
            f"${metrics.total_cost_usd:.6f}",
            f"{top_score:.2f}",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{source_id}_routing.json"
    report_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    console.print(table)
    console.print(f"[green]Saved routing report to {report_path}[/green]")


@app.command("generate-pack")
def generate_pack(
    source_id: Annotated[str, typer.Option(help="Source ID (e.g., src_08)")] = "src_08",
    processed_dir: Annotated[Path, typer.Option(help="Processed transcripts dir")] = Path(
        "data/processed_transcripts"
    ),
    export_dir: Annotated[Path, typer.Option(help="Exports output directory")] = Path(
        "data/exports"
    ),
    top_k: Annotated[int, typer.Option(help="Number of top clips to export")] = 3,
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Use offline simulators instead of live models")
    ] = False,
    cut_clips: Annotated[
        bool, typer.Option("--cut-clips", help="Download source video and cut MP4 clips via ffmpeg")
    ] = False,
) -> None:
    """Rank clips via hybrid router, generate grounded copy, and export SRT/MD/JSON."""
    transcript_path = processed_dir / f"{source_id}.json"
    if not transcript_path.exists():
        raise typer.BadParameter(f"Transcript not found: {transcript_path}. Run ingest-all first.")

    transcript = NormalizedTranscript.model_validate_json(
        transcript_path.read_text(encoding="utf-8")
    )
    candidates = generate_candidates(transcript)[:20]
    local_prov, cloud_prov = _build_providers(
        local_model="llama3.2:1b", cloud_model="gpt-4o-mini", simulate=simulate
    )
    store = TelemetryStore(db_path=Path("data/clipsmith.db"))
    client = UnifiedLLMClient(store=store, use_cache=True)

    effective_mode = (
        "hybrid" if (simulate or os.getenv("CLIPSMITH_CLOUD_API_KEY")) else "local-only"
    )
    router = HybridClipRouter(
        local_provider=local_prov,
        cloud_provider=cloud_prov,
        client=client,
        policy=RoutingPolicy(
            mode=effective_mode,
            stage1_keep_ratio=0.30,
            max_run_budget_usd=0.25,
            strict=not simulate,
        ),
    )
    metrics = router.rank_candidates(candidates)
    selected = metrics.top_clips[:top_k]

    writer_prov: LLMProvider = GroundedCopySimulator() if simulate else cloud_prov
    critic_prov: LLMProvider = GroundedCopySimulator() if simulate else cloud_prov

    packages: list[VerifiedClipPackage] = []
    for idx, scored in enumerate(selected, start=1):
        packages.append(
            generate_verified_clip_package(
                rank=idx,
                scored_clip=scored,
                writer_provider=writer_prov,
                critic_provider=critic_prov,
                client=client,
                run_id=metrics.run_id,
                max_revisions=2,
            )
        )

    out_path = export_verified_pack(transcript, packages, out_root=export_dir)

    table = Table(title=f"Phase 4 Verified Clip Export Pack â€” {source_id}")
    table.add_column("Rank", justify="right")
    table.add_column("Window (s)")
    table.add_column("Score", justify="right")
    table.add_column("Status")
    table.add_column("Revisions", justify="right")
    table.add_column("Shorts Title")

    for pkg in packages:
        c = pkg.scored_clip.candidate
        table.add_row(
            str(pkg.rank),
            f"{c.start_sec:.1f}â€“{c.end_sec:.1f}",
            f"{pkg.scored_clip.overall_score:.2f}",
            pkg.verification_status,
            str(pkg.revision_rounds_used),
            pkg.copy_draft.youtube_shorts_title[:55],
        )

    console.print(table)
    console.print(f"[green]Exported JSON, Markdown, and SRT files to {out_path}[/green]")

    import sqlite3
    import subprocess
    from datetime import datetime

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_bundle_dir = Path("runs") / f"{stamp}_{source_id}"
    run_bundle_dir.mkdir(parents=True, exist_ok=True)
    (run_bundle_dir / "source_and_transcript.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )
    (run_bundle_dir / "picked_clips.json").write_text(
        json.dumps([pkg.model_dump() for pkg in packages], indent=2), encoding="utf-8"
    )
    with sqlite3.connect("data/clipsmith.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM model_calls WHERE run_id = ? ORDER BY id ASC", (metrics.run_id,)
        ).fetchall()
        (run_bundle_dir / "model_calls.json").write_text(
            json.dumps([dict(r) for r in rows], indent=2), encoding="utf-8"
        )

    source_url = getattr(transcript, "url", None) or getattr(transcript, "source_url", None)
    if not source_url:
        meta_file = Path("data/raw_transcripts") / f"{source_id}.meta.json"
        if meta_file.exists():
            source_url = json.loads(meta_file.read_text(encoding="utf-8")).get("url")
    if not source_url:
        sources_file = Path("data/sources.json")
        if sources_file.exists():
            sources_data = json.loads(sources_file.read_text(encoding="utf-8")).get("sources", [])
            for item in sources_data:
                if item.get("id") == source_id:
                    source_url = item.get("url")
                    break
    if source_url:
        st_path = run_bundle_dir / "source_and_transcript.json"
        if st_path.exists():
            st_data = json.loads(st_path.read_text(encoding="utf-8"))
            st_data["source_url"] = source_url
            st_path.write_text(json.dumps(st_data, indent=2), encoding="utf-8")
    if cut_clips and source_url:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cache_video = Path("data/raw_videos") / f"{source_id}.mp4"
        cache_video.parent.mkdir(parents=True, exist_ok=True)
        if not cache_video.exists():
            console.print(f"[cyan]Downloading source video for {source_id} via yt-dlp...[/cyan]")
            subprocess.run(
                [
                    "yt-dlp",
                    "--ffmpeg-location",
                    ffmpeg_exe,
                    "-f",
                    "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]/best",
                    "--merge-output-format",
                    "mp4",
                    "-o",
                    str(cache_video),
                    str(source_url),
                ],
                check=True,
            )
        clips_dir = run_bundle_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        for pkg in packages:
            c = pkg.scored_clip.candidate
            clip_mp4 = clips_dir / f"clip_{pkg.rank:02d}_{c.start_sec:.1f}s_{c.end_sec:.1f}s.mp4"
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-ss",
                    f"{c.start_sec:.2f}",
                    "-to",
                    f"{c.end_sec:.2f}",
                    "-i",
                    str(cache_video),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-c:a",
                    "aac",
                    str(clip_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        console.print(f"[green]Cut {len(packages)} MP4 clips into {clips_dir}[/green]")

    console.print(
        f"[bold green]Saved complete per-run evidence bundle to {run_bundle_dir}[/bold green]"
    )


@app.command("eval-all")
def eval_all(
    processed_dir: Annotated[Path, typer.Option(help="Processed transcripts dir")] = Path(
        "data/processed_transcripts"
    ),
    out_dir: Annotated[Path, typer.Option(help="Evaluation reports dir")] = Path(
        "data/eval_reports"
    ),
    simulate: Annotated[
        bool, typer.Option("--simulate", help="Use offline simulators instead of live models")
    ] = False,
) -> None:
    """Benchmark local-only, cloud-only, and hybrid routing across all processed transcripts."""
    import shutil

    shutil.rmtree(out_dir / "sqlite_runs", ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_prov, cloud_prov = _build_providers(
        local_model="llama3.2:1b", cloud_model="gpt-4o-mini", simulate=simulate
    )
    report = run_corpus_benchmark(
        processed_dir=processed_dir,
        local_provider=local_prov,
        cloud_provider=cloud_prov,
        work_dir=out_dir / "sqlite_runs",
    )

    json_path = out_dir / "benchmark_summary.json"
    md_path = out_dir / "benchmark_summary.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    save_benchmark_markdown(report, md_path)

    table = Table(title=f"Phase 5 Corpus Benchmark ({report.sources_count} Sources)")
    table.add_column("Mode")
    table.add_column("Stage 1", justify="right")
    table.add_column("Stage 2", justify="right")
    table.add_column("Mean Top-1", justify="right")
    table.add_column("Top-3 Overlap", justify="right")
    table.add_column("Mean Latency (ms)", justify="right")
    table.add_column("Total Cost (USD)", justify="right")

    for p in report.policies:
        table.add_row(
            p.mode,
            str(p.total_stage1_calls),
            str(p.total_stage2_calls),
            f"{p.mean_top1_score:.2f}",
            f"{p.top3_overlap_vs_cloud:.2f}",
            f"{p.mean_latency_ms:.1f}",
            f"${p.total_cost_usd:.6f}",
        )

    console.print(table)
    console.print(
        f"[green]Hybrid cost savings: {report.cost_savings_hybrid_vs_cloud_pct:.1f}% | "
        f"Latency reduction: {report.latency_reduction_hybrid_vs_cloud_pct:.1f}% | "
        f"Grounding verified: {report.grounding_verified_rate_pct:.1f}%[/green]"
    )


if __name__ == "__main__":
    app()
