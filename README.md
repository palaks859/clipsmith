**ClipSmith** is a hybrid local-and-cloud clip-selection pipeline with a deterministic + LLM grounding critic and structured SQLite telemetry.

﻿# ClipSmith

> **Measured vs. Simulated Transparency:** All multi-source corpus numbers in the `[SIMULATED]` section below (`66.3%` cost reduction, `58.2%` latency reduction, `100.0%` grounding) were generated via deterministic offline simulators (`ollama_sim` / `cloud_sim`) for CI regression testing. Real live inference results (`ollama/llama3.2:1b`) are documented in [`docs/real_run_src_01.md`](docs/real_run_src_01.md) and [`docs/live_corpus_benchmark.md`](docs/live_corpus_benchmark.md) and logged per-run under `runs/`.
>
> **Source Corpus & License Note:** All 15 benchmark videos listed in [`data/sources.json`](data/sources.json) are publicly available educational and technical YouTube videos audited under the **Standard YouTube License** and used strictly for private research and local evaluation. Cut `.mp4` clips are generated locally and excluded from git.

**ClipSmith** is a hybrid local-cloud AI pipeline that ingests long-form technical video transcripts, segments them by semantic topic drift, ranks highlight-worthy short clips using a two-stage local/cloud router, verifies social copy against source transcripts via a deterministic + LLM critic loop, and exports ready-to-publish JSON, Markdown, `.srt` subtitles, and cut `.mp4` clips.

## Measured Live Run (`src_01` - `ollama/llama3.2:1b`, Clean-Cache Local-Only)

Full report, telemetry breakdown (`runs/20261213_073912_src_01`, 27 cold calls, `0` cache hits, `85,787.2 ms`), and clip-by-clip failure analysis: **[`docs/real_run_src_01.md`](docs/real_run_src_01.md)**.

| Rank | Window (s) | Score | Model | Status | Revisions | Shorts Title |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| 1 | `0.1s - 49.0s` | `3.00` | `ollama/llama3.2:1b` | `verified` | 1 | Prime Numbers: A Game-Changer for Computer Scientists |
| 2 | `49.0s - 114.9s` | `3.00` | `ollama/llama3.2:1b` | `verified` | 0 | How Prime Numbers Are Used In Cryptography |
| 3 | `114.9s - 162.0s` | `3.00` | `ollama/llama3.2:1b` | `verified` | 0 | Cryptography is the diffie-hellman key exchange which i |

## Number Provenance & Regeneration Audit

Every metric published in this repository traces to a single regenerating command:

| Metric / Claim | Value | Mode & Model | Source File | Regenerating Command |
| :--- | :--- | :--- | :--- | :--- |
| Clean-cache `src_01` calls & latency | `27` calls (`0` cache hits), `85,787.2 ms`, `$0.000000` | Live (`ollama/llama3.2:1b`, `strict=True`) | `runs/20261213_073912_src_01/model_calls.json` | `clipsmith generate-pack --source-id src_01 --cut-clips` (after backing up `data/clipsmith.db`) |
| 14-source live corpus calls & latency | `261` calls, `3,193.4 ms` mean latency, `$0.000000` | Live (`ollama/llama3.2:1b`, `strict=True`) | `docs/live_corpus_benchmark.md` (`live_corpus_benchmark.db`) | `python scripts/generate_live_benchmark.py` |
| Live Top-3 deterministic grounding rate | `34 / 34` (`100.0%`) | Live (`ollama/llama3.2:1b`, `strict=True`) | `docs/live_corpus_benchmark.md` | `python scripts/generate_live_benchmark.py` |
| Human-aligned Precision@3 (`IoU >= 0.50`) | `5 / 14` (`35.7%`) across 5 sources (15 gold windows) | Live (`ollama/llama3.2:1b`, `strict=True`) | `docs/live_corpus_benchmark.md` & `data/human_picks.json` | `python scripts/generate_live_benchmark.py` |
| Multi-source cost & latency reduction | `66.3%` cost reduction, `58.2%` latency reduction | `[SIMULATED]` (`ollama_sim` + `cloud_sim`) | `data/eval_reports/benchmark_report.md` | `clipsmith eval-all --simulate` |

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

*Simulated CI baseline (`ollama_sim` + `cloud_sim`):* routing the top 30% of Stage 1 candidates cuts Stage 2 calls by **66.7%** (68 vs. 204), simulated API cost by **66.3%** (\$0.005430 vs. \$0.016129), and simulated latency by **58.2%** (1005.4 ms vs. 2404.3 ms). Live multi-source corpus results are tracked in [`docs/live_corpus_benchmark.md`](docs/live_corpus_benchmark.md).

## Quickstart (Windows PowerShell)

~~~powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# Live local run (requires Ollama serving llama3.2:1b; fails loudly if offline)
ollama serve
ollama pull llama3.2:1b
clipsmith ingest-all
clipsmith generate-pack --source-id src_01 --cut-clips

# Regenerate 14-source live corpus & human-IoU benchmark
python scripts/generate_live_benchmark.py

# Offline CI / deterministic simulation mode
clipsmith route-compare --source-id src_08 --simulate
clipsmith generate-pack --source-id src_08 --simulate
clipsmith eval-all --simulate
~~~

## Optional Cloud Stage 2 Provider

Set `CLIPSMITH_CLOUD_API_KEY` (and optional `CLIPSMITH_CLOUD_BASE_URL`) to route Stage 2 reranking and copywriting to an OpenAI-compatible cloud endpoint (`cloud_openai_compat/gpt-4o-mini`). Without `CLIPSMITH_CLOUD_API_KEY`, live runs execute in `local-only` mode on `ollama/llama3.2:1b` and record exact provider/model names in `model_calls.json`.

## Quality & CI Checks

~~~powershell
ruff check .
ruff format --check .
mypy src
pytest -v
~~~

## Live 15-Source Hybrid Benchmark (`llama3.2:1b` + `gemini-3.5-flash-lite`)

Evaluated across 15 corpus sources (`14` evaluable transcripts, `204` candidate windows, `100.0%` grounding verification pass rate):

| Mode | Stage 1 Calls | Stage 2 Calls | Mean Top-1 | Top-3 Overlap vs. Cloud | Mean Latency / Source | Total Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `local-only` | 204 | 0 | 3.514 | 0.333 | 45,312.11 ms | $0.000000 |
| `cloud-only` | 0 | 204 | 3.571 | 1.000 | 57,879.68 ms | $0.020474 |
| `hybrid` | 204 | 37 | 3.286 | 0.357 | 1.72 ms (cache hit) | $0.000000 (cache hit) |

> **Cache transparency note:** `eval_shared_cache.db` was shared across passes in `eval-all`, so `hybrid` served its `204` Stage 1 and `37` Stage 2 calls (`-81.9%` cloud routing reduction vs. `cloud-only`) from SQLite cache (`1.72 ms` mean latency, `$0.0` incremental cost).
