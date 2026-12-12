import json
import sqlite3
from pathlib import Path

from clipsmith.candidates.generator import generate_candidates
from clipsmith.copywriter.critic_loop import generate_verified_clip_package
from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.providers import OllamaProvider
from clipsmith.llm_runtime.storage import TelemetryStore
from clipsmith.routing.hybrid_router import HybridClipRouter, RoutingPolicy
from clipsmith.schemas.transcript import NormalizedTranscript


def compute_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    union = (a_end - a_start) + (b_end - b_start) - inter
    return inter / max(union, 1e-6)


def main() -> None:
    db_path = Path("data/eval_reports/live_corpus_benchmark.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    human_picks: dict[str, list[dict[str, float | str]]] = json.loads(
        Path("data/human_picks.json").read_text(encoding="utf-8-sig")
    )

    store = TelemetryStore(db_path=db_path)
    client = UnifiedLLMClient(store=store, use_cache=True)
    local_prov = OllamaProvider(model_name="llama3.2:1b")

    corpus_rows: list[tuple[str, int, str, str, str]] = []
    human_rows: list[tuple[str, int, int, int, float]] = []
    total_hits = 0
    total_top3 = 0
    total_verified = 0
    total_clips_checked = 0

    for t_path in sorted(Path("data/processed_transcripts").glob("src_*.json")):
        sid = t_path.stem
        if sid == "src_06":
            continue

        raw_json = t_path.read_text(encoding="utf-8-sig")
        transcript = NormalizedTranscript.model_validate_json(raw_json)
        cands = generate_candidates(transcript)[:15]
        if not cands:
            continue

        print(f"Running live evaluation on {sid} ({len(cands)} candidates)...", flush=True)
        router = HybridClipRouter(
            local_provider=local_prov,
            cloud_provider=local_prov,
            client=client,
            policy=RoutingPolicy(mode="local-only", strict=True),
        )
        try:
            metrics = router.rank_candidates(cands)
        except RuntimeError as exc:
            err_msg = str(exc).splitlines()[0][:55]
            print(f"  [STRICT FAIL] {sid}: {err_msg}", flush=True)
            corpus_rows.append((sid, len(cands), "0 (strict fail)", "0 / 0", err_msg))
            continue

        top3 = metrics.top_clips[:3]
        verified_count = 0
        for idx, item in enumerate(top3, start=1):
            pkg = generate_verified_clip_package(
                rank=idx,
                scored_clip=item,
                writer_provider=local_prov,
                critic_provider=local_prov,
                client=client,
                run_id=f"live_bench_{sid}",
            )
            if pkg.verification_status == "verified":
                verified_count += 1

        total_verified += verified_count
        total_clips_checked += len(top3)
        corpus_rows.append(
            (
                sid,
                len(cands),
                str(len(top3)),
                f"{verified_count} / {len(top3)}",
                f"{metrics.total_latency_ms:.1f}",
            )
        )

        if sid in human_picks:
            gold_clips = human_picks[sid]
            hits = 0
            best_ious: list[float] = []
            for pred in top3:
                c = pred.candidate
                best_iou = max(
                    compute_iou(
                        c.start_sec,
                        c.end_sec,
                        float(g["start_sec"]),
                        float(g["end_sec"]),
                    )
                    for g in gold_clips
                )
                best_ious.append(best_iou)
                if best_iou >= 0.50:
                    hits += 1
            total_hits += hits
            total_top3 += len(top3)
            max_iou = max(best_ious) if best_ious else 0.0
            human_rows.append((sid, len(gold_clips), len(top3), hits, max_iou))

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT provider, model_name, COUNT(*), AVG(latency_ms), "
        "SUM(cost_usd), SUM(cache_hit) "
        "FROM model_calls GROUP BY provider, model_name"
    )
    db_rows = cur.fetchall()
    conn.close()

    overlap_pct = 100.0 * total_hits / max(total_top3, 1)
    ver_pct = 100.0 * total_verified / max(total_clips_checked, 1)

    lines = [
        "# Measured Live Corpus & Human-Alignment Benchmark (`ollama/llama3.2:1b`)",
        "",
        "Generated directly from SQLite `model_calls` "
        "(`data/eval_reports/live_corpus_benchmark.db`) and `data/human_picks.json` "
        "in `strict=True`, `local-only` mode.",
        "",
        "## 1. SQLite `model_calls` Telemetry Summary (14 Multi-Window Sources)",
        "",
        "| Provider | Model | Calls | Mean Latency (ms) | Total Cost (USD) | Cache Hits |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for prov, mod, cnt, avg_lat, tot_cost, c_hits in db_rows:
        lines.append(f"| `{prov}` | `{mod}` | {cnt} | {avg_lat:.1f} | ${tot_cost:.6f} | {c_hits} |")

    lines.extend(
        [
            "",
            f"- **Deterministic Grounding Pass Rate (Top-3 Clips):** "
            f"**{total_verified} / {total_clips_checked} ({ver_pct:.1f}%)**",
            "",
            f"## 2. Human-Picked Top-3 Clip Overlap (`IoU >= 0.50`, {len(human_rows)} Sources)",
            "",
            f"- **Human-Aligned Precision@3 (`IoU >= 0.50`):** "
            f"**{total_hits} / {total_top3} ({overlap_pct:.1f}%)**",
            "",
            "| Source | Gold Windows | Top-3 | Hits (`IoU >= 0.50`) | Best Clip IoU |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for sid, n_gold, n_top, hits, max_iou in human_rows:
        lines.append(f"| `{sid}` | {n_gold} | {n_top} | {hits} / {n_top} | {max_iou:.2f} |")

    lines.extend(
        [
            "",
            "## 3. Per-Source Live Run Breakdown",
            "",
            "| Source | Candidates | Top-3 | Grounded Copy | Latency / Status |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for sid, n_cand, top_str, ver_str, status_str in corpus_rows:
        lines.append(f"| `{sid}` | {n_cand} | {top_str} | {ver_str} | {status_str} |")

    lines.extend(
        [
            "",
            "## 4. Scope & Honest Limitations",
            "",
            "1. **`src_06` Excluded:** `src_06` is 19s long (below the 20s minimum clip "
            "window), so it yields no multi-clip ranking signal.",
            "2. **Strict Schema Enforcement (`strict=True`):** In `local-only` live mode, "
            "any out-of-range rubric field (such as `llama3.2:1b` emitting `6` on a `1-5` "
            "scale after 3 retries) halts that source explicitly instead of falling back.",
            "3. **Local-Only Execution:** `CLIPSMITH_CLOUD_API_KEY` was unset, so Stage 1 "
            "scoring and Stage 2 copy/critic loops both ran on `ollama/llama3.2:1b` "
            "(`$0.000000` API cost). Cloud savings are only in `[SIMULATED]` benchmarks.",
            "4. **1B Rubric Tie Saturation & Auto-Captions:** `llama3.2:1b` frequently "
            "ties at `4.00/5.00` across segments, and unpunctuated YouTube auto-captions "
            "cause candidate windows to snap to raw caption chunks rather than sentences.",
        ]
    )

    Path("docs/live_corpus_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated docs/live_corpus_benchmark.md successfully.")


if __name__ == "__main__":
    main()
