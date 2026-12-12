# ClipSmith

> **Measured vs. Simulated Transparency:** All multi-source corpus numbers in the `[SIMULATED]` section below (`66.3%` cost reduction, `58.2%` latency reduction, `100.0%` grounding) were generated via deterministic offline simulators (`ollama_sim` / `cloud_sim`) for CI regression testing. Real live inference results (`ollama/llama3.2:1b`) are documented in [`docs/real_run_src_01.md`](docs/real_run_src_01.md) | [Measured 14-Source Live & Human-IoU Benchmark](docs/live_corpus_benchmark.md) and logged per-run under `runs/`.

**ClipSmith** is a hybrid local-cloud AI pipeline that ingests long-form technical video transcripts, segments them by semantic topic drift, ranks highlight-worthy short clips using a two-stage local/cloud router, verifies social copy against source transcripts via a deterministic + LLM critic loop, and exports ready-to-publish JSON, Markdown, `.srt` subtitles, and cut `.mp4` clips.

## Measured Live Run (`src_01` - `ollama/llama3.2:1b`, Local-Only)

Full report, telemetry breakdown, and honest failure analysis: **[`docs/real_run_src_01.md`](docs/real_run_src_01.md)**.

| Rank | Window (s) | Score | Model | Status | Shorts Title |
| :--- | :--- | ---: | :--- | :--- | :--- |
| 1 | `0.1s - 49.0s` | `4.00` | `ollama/llama3.2:1b` | `verified` | How to Find if a Number is Prime or Not! |
| 2 | `49.0s - 114.9s` | `4.00` | `ollama/llama3.2:1b` | `verified` | Unlocking the Secrets of Prime Numbers |
| 3 | `114.9s - 162.0s` | `4.00` | `ollama/llama3.2:1b` | `verified` | Cryptography is the diffie-hellman key exchange |

## Architecture

- **Phase 1 (Ingest & Segment):** Word/sentence alignment from YouTube JSON3 transcripts + embedding-based topic segmentation snapped to sentence boundaries.
- **Phase 2 (Candidate Generation):** Overlap-deduplicated clip windows (20-60s) with structured Pydantic rubric scoring and retry fallback.
- **Phase 3 (Hybrid Local-Cloud Router):** Two-stage routing (`local-only`, `cloud-only`, `hybrid`) with `strict=True` fail-loudly enforcement (no silent fallback to heuristics/simulators) backed by SQLite telemetry and response caching.
- **Phase 4 (Grounded Copywriter + Critic Loop):** Generates 3 hooks, YouTube Shorts title, LinkedIn and X posts with verbatim quotes, verified by a deterministic + LLM critic auto-revision loop, plus `.srt` subtitles and `ffmpeg` `.mp4` cuts.
- **Phase 5 (Eval Harness, Streamlit UI & CI):** Multi-source corpus evaluation (`eval-all`), interactive Streamlit studio, and GitHub Actions CI.

## Multi-Source Benchmark [SIMULATED - CI Regression Only] (15 Transcripts, 204 Candidates)

| Routing Policy | Stage 1 (Local) | Stage 2 (Cloud) | Mean Top-1 Score | Top-3 Overlap vs. Cloud | Grounding Pass Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `local-only` | 204 | 0 | 3.73 / 5.00 | 1.00 | - |
| `cloud-only` | 0 | 204 | 3.93 / 5.00 | 1.00 | - |
| `hybrid` (Stage 1 30% gate) | 204 | 68 | 3.93 / 5.00 | 1.00 | **100.0%** |

*Simulated CI baseline (`ollama_sim` + `cloud_sim`):* routing the top 30% of Stage 1 candidates cuts Stage 2 calls by **66.7%** (68 vs. 204), simulated API cost by **66.3%** ($0.005430 vs. $0.016129), and simulated latency by **58.2%** (1005.4 ms vs. 2404.3 ms). Live multi-source corpus benchmarks are tracked separately.

## Quickstart (Windows PowerShell)

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# Live local run (requires Ollama serving llama3.2:1b; fails loudly if offline)
ollama serve
ollama pull llama3.2:1b
clipsmith ingest-all
clipsmith generate-pack --source-id src_01 --cut-clips

# Offline CI / deterministic simulation mode
clipsmith route-compare --source-id src_08 --simulate
clipsmith generate-pack --source-id src_08 --simulate
clipsmith eval-all --simulate
```

## Optional Cloud Stage 2 Provider

Set `CLIPSMITH_CLOUD_API_KEY` (and optional `CLIPSMITH_CLOUD_BASE_URL`) to route Stage 2 reranking and copywriting to an OpenAI-compatible cloud endpoint (`cloud_openai_compat/gpt-4o-mini`). Without `CLIPSMITH_CLOUD_API_KEY`, live runs execute in `local-only` mode on `ollama/llama3.2:1b` and record exact provider/model names in `model_calls.json`.

## Quality & CI Checks

```powershell
ruff check .
ruff format --check .
mypy src
pytest -v
```
