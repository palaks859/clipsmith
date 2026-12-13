# Measured Live Corpus & Human-Alignment Benchmark (`ollama/llama3.2:1b`)

Generated directly from SQLite `model_calls` (`data/eval_reports/live_corpus_benchmark.db`) and `data/human_picks.json` in `strict=True`, `local-only` mode.

## 1. SQLite `model_calls` Telemetry Summary (14 Multi-Window Sources)

| Provider | Model | Calls | Mean Latency (ms) | Total Cost (USD) | Cache Hits |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ollama` | `llama3.2:1b` | 261 | 3193.4 | $0.000000 | 0 |

- **Deterministic Grounding Pass Rate (Top-3 Clips):** **34 / 34 (100.0%)**

## 2. Human-Picked Top-3 Clip Overlap (`IoU >= 0.50`, 5 Sources)

- **Human-Aligned Precision@3 (`IoU >= 0.50`):** **5 / 14 (35.7%)**

| Source | Gold Windows | Top-3 | Hits (`IoU >= 0.50`) | Best Clip IoU |
| :--- | ---: | ---: | ---: | ---: |
| `src_01` | 3 | 2 | 2 / 2 | 1.00 |
| `src_04` | 3 | 3 | 1 / 3 | 0.52 |
| `src_08` | 3 | 3 | 1 / 3 | 0.71 |
| `src_11` | 3 | 3 | 0 / 3 | 0.00 |
| `src_14` | 3 | 3 | 1 / 3 | 0.69 |

## 3. Per-Source Live Run Breakdown

| Source | Candidates | Top-3 | Grounded Copy | Latency / Status |
| :--- | ---: | ---: | ---: | ---: |
| `src_01` | 15 | 2 | 2 / 2 | 47878.0 |
| `src_02` | 15 | 2 | 2 / 2 | 47765.2 |
| `src_03` | 15 | 2 | 2 / 2 | 46799.6 |
| `src_04` | 15 | 3 | 3 / 3 | 47519.1 |
| `src_05` | 15 | 3 | 3 / 3 | 46896.9 |
| `src_07` | 15 | 2 | 2 / 2 | 48001.7 |
| `src_08` | 15 | 3 | 3 / 3 | 48177.3 |
| `src_09` | 15 | 3 | 3 / 3 | 46363.4 |
| `src_10` | 15 | 2 | 2 / 2 | 47487.9 |
| `src_11` | 15 | 3 | 3 / 3 | 47003.7 |
| `src_12` | 15 | 2 | 2 / 2 | 46628.1 |
| `src_13` | 15 | 2 | 2 / 2 | 46440.8 |
| `src_14` | 15 | 3 | 3 / 3 | 46725.7 |
| `src_15` | 9 | 2 | 2 / 2 | 29187.5 |

## 4. Scope & Honest Limitations

1. **`src_06` Excluded:** `src_06` is 19s long (below the 20s minimum clip window), so it yields no multi-clip ranking signal.
2. **Strict Schema Enforcement (`strict=True`):** In `local-only` live mode, any out-of-range rubric field (such as `llama3.2:1b` emitting `6` on a `1-5` scale after 3 retries) halts that source explicitly instead of falling back.
3. **Local-Only Execution:** `CLIPSMITH_CLOUD_API_KEY` was unset, so Stage 1 scoring and Stage 2 copy/critic loops both ran on `ollama/llama3.2:1b` (`$0.000000` API cost). Cloud savings are only in `[SIMULATED]` benchmarks.
4. **1B Rubric Tie Saturation & Auto-Captions:** `llama3.2:1b` frequently ties at `4.00/5.00` across segments, and unpunctuated YouTube auto-captions cause candidate windows to snap to raw caption chunks rather than sentences.
## 5. Hardware, Software & Reproducibility Environment

- **Run Date:** December 13, 2026
- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`, 64-bit)
- **CPU / GPU / RAM:** 12th Gen Intel Core i5-12450H (8C/12T), NVIDIA GeForce RTX 3050 Laptop GPU (driver `32.0.16.1091`), 15.68 GB RAM
- **Ollama Version & Model:** `ollama 0.40.22` | `llama3.2:1b` (digest `baf6a787fdff`, 1.3 GB)
- **Python & Key Packages:** Python `3.12.16`, `pydantic 2.14.4`, `httpx 0.29.0`, `sentence-transformers 6.3.0`, `torch 2.15.0`, `yt-dlp 2026.12.6`, `imageio-ffmpeg 0.8.2`
- **Regenerating Command:** `python scripts/generate_live_benchmark.py` (reads `data/processed_transcripts/src_*.json` and `data/human_picks.json`, writes `data/eval_reports/live_corpus_benchmark.db` and `docs/live_corpus_benchmark.md`)
