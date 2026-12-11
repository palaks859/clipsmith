# ClipSmith

> **Benchmark Transparency Notice (Updated Dec 11, 2026):** All 15-source corpus numbers below (`66.3%` cost reduction, `58.2%` latency reduction, `100.0%` grounding) are **SIMULATED** (generated via deterministic offline simulators `ollama_sim` / `cloud_sim` for CI regression testing). **MEASURED** live inference runs (`ollama/llama3.2` + cloud APIs) are logged per-run under `runs/`.


**ClipSmith** is a hybrid local-cloud AI pipeline that ingests long-form technical video transcripts, segments them by semantic topic drift, ranks highlight-worthy short clips using a two-stage local/cloud router, verifies social copy against source transcripts via a deterministic + LLM critic loop, and exports ready-to-publish JSON, Markdown, and `.srt` subtitle packs.

## Architecture

- **Phase 1 (Ingest & Segment):** Word/sentence alignment from YouTube JSON3 transcripts + embedding-based topic segmentation snapped to sentence boundaries.
- **Phase 2 (Candidate Generation):** Overlap-deduplicated clip windows (20-60s) with structured Pydantic rubric scoring and retry fallback.
- **Phase 3 (Hybrid Local-Cloud Router):** Two-stage routing (`local-only`, `cloud-only`, `hybrid`) backed by SQLite telemetry and response caching.
- **Phase 4 (Grounded Copywriter + Critic Loop):** Generates 3 hooks, YouTube Shorts title, LinkedIn and X posts with verbatim quotes, verified by a deterministic + LLM critic auto-revision loop.
- **Phase 5 (Eval Harness, Streamlit UI & CI):** Multi-source corpus evaluation (`eval-all`), interactive Streamlit studio, and GitHub Actions CI.

## Multi-Source Benchmark [SIMULATED] (15 Real Video Transcripts, 204 Candidates)

| Routing Policy | Stage 1 (Local) | Stage 2 (Cloud) | Mean Top-1 Score | Top-3 Overlap vs. Cloud | Grounding Pass Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `local-only` | 204 | 0 | 3.73 / 5.00 | 1.00 | - |
| `cloud-only` | 0 | 204 | 3.93 / 5.00 | 1.00 | - |
| `hybrid` (Stage 1 30% gate) | 204 | 68 | 3.93 / 5.00 | 1.00 | **100.0%** |

Routing only the top 30% of local-screened candidates to Stage 2 cuts cloud reranking calls by **66.7%** (68 vs. 204 calls), reduces total API cost by **66.3%** ($0.005430 vs. $0.016129), and lowers mean latency by **58.2%** (1005.4 ms vs. 2404.3 ms) while preserving **3.93 / 5.00** mean top-1 clip quality and **100.0%** grounding verification across exported packages.

## Quickstart (Windows PowerShell)

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

clipsmith ingest-all
clipsmith baseline --source-id src_08
clipsmith route-compare --source-id src_08
clipsmith generate-pack --source-id src_08
clipsmith eval-all
streamlit run app/streamlit_app.py
```

## Optional Live Providers

- **Local Ollama:** Run `ollama serve` and `ollama pull llama3.2` to route Stage 1 to local inference (falls back automatically to deterministic offline simulators when Ollama is stopped).
- **Cloud OpenAI-Compatible API:** Set `CLIPSMITH_CLOUD_API_KEY` (and optional `CLIPSMITH_CLOUD_BASE_URL`) to enable live Stage 2 cloud reranking and copywriting.

## Quality & CI Checks

```powershell
ruff check .
ruff format --check .
mypy src
pytest -v
```
