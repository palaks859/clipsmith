# Live End-to-End Run Report - src_01 (Prime Numbers & RSA Encryption)

- **Run Bundle:** `runs/20261213_073912_src_01` (clean-cache run after backing up `data/clipsmith.db` to `backups/clipsmith_backup_20261213.db`)
- **Source Video:** `src_01` - *Computerphile - How RSA Encryption Works* (`https://www.youtube.com/watch?v=JD72Ry60eP4`, Standard YouTube License — used strictly for private research and local evaluation)
- **Execution Mode:** `live (local-only)` — no simulated providers, no heuristic fallback (`strict=True`)
- **Models Recorded in `model_calls.json`:** `ollama/llama3.2:1b` (digest `baf6a787fdff`, 1.3 GB)
- **Telemetry Summary:** `27` total model calls (`0` SQLite cache hits — cold run), `85,787.2 ms` (`85.8s`) cumulative model latency, `$0.000000` API cost
- **Artifacts Generated:** `picked_clips.json`, `source_and_transcript.json`, `model_calls.json`, 3 `.srt` subtitle files (`data/exports/src_01/`), and 3 cut `.mp4` clips (`runs/20261213_073912_src_01/clips/`)

## Hardware & Software Environment

- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`, 64-bit)
- **CPU:** 12th Gen Intel Core i5-12450H (8 cores, 12 logical processors)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (driver `32.0.16.1091`) + Intel UHD Graphics
- **RAM:** 15.68 GB
- **Ollama:** `0.40.22` | Model: `llama3.2:1b` (`baf6a787fdff`)
- **Python & Key Packages:** Python `3.12.16`, `pydantic 2.14.4`, `httpx 0.29.0`, `sentence-transformers 6.3.0`, `torch 2.15.0`, `yt-dlp 2026.12.6`, `imageio-ffmpeg 0.8.2`

## Top-3 Verified Clips (`ollama/llama3.2:1b`, Clean-Cache Run)

| Rank | Window (s) | Duration | Score | Status | Revisions | YouTube Shorts Title |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| 1 | `0.1s - 49.0s` | 48.9s | `3.00` | `verified` | 1 | Prime Numbers: A Game-Changer for Computer Scientists |
| 2 | `49.0s - 114.9s` | 65.9s | `3.00` | `verified` | 0 | How Prime Numbers Are Used In Cryptography |
| 3 | `114.9s - 162.0s` | 47.1s | `3.00` | `verified` | 0 | Cryptography is the diffie-hellman key exchange which i |

## Clip-by-Clip Review (Good Picks vs. Weak Picks)

- **Good Pick #1 (`0.1s - 49.0s`, `clip_01_0.1s_49.0s.mp4`):** Opens cleanly at the start of the video, introduces the central question (*"can you instantly tell whether [91] is a prime number or not"*), and builds a complete standalone hook. During copy generation, `llama3.2:1b` initially failed deterministic grounding on round 0 (`copy_gen_r0` -> `critic_r0`) and auto-revised cleanly on round 1 (`copy_gen_r1` -> `critic_r1`).
- **Good Pick #2 (`49.0s - 114.9s`, `clip_02_49.0s_114.9s.mp4`):** Captures the core computational asymmetry of RSA—verifying $7 \times 13 = 91$ is trivial while factoring is hard—and bridges directly into cryptography applications.
- **Weak Pick #1 (`49.0s - 114.9s` boundary):** Because YouTube auto-captions on `src_01` lack sentence-ending punctuation (`.!?`), the cut begins mid-thought right after *"whether it's a"* (`49.0s`) rather than at a clean prosodic pause.
- **Weak Pick #2 (`114.9s - 162.0s`, `clip_03_114.9s_162.0s.mp4`):** Suffers from 1B score tie saturation (`3.00 / 5.00` across all top windows) and produces a truncated, uncapitalized Shorts title (*"Cryptography is the diffie-hellman key exchange which i"*), while higher-payoff visual segments later in the video (e.g., the 600-digit RSA modulus challenge at `261.3s - 310.3s` or the 91-hour clock modular arithmetic demo at `360.8s`) were not surfaced above the opening 3 minutes.

## Honest Weaknesses & System Findings

1. **Score Tie Saturation on `llama3.2:1b`:** All three top candidates tied at `3.00 / 5.00` on the 5-dimension rubric, making cross-segment diversity and non-overlap filtering (`IoU < 0.05`) essential.
2. **Unpunctuated Auto-Caption Boundaries:** Auto-generated JSON3 captions omit terminal punctuation, causing segment boundaries to split mid-clause.
3. **Local-Only Execution (`$0.00` API Cost):** Without `CLIPSMITH_CLOUD_API_KEY`, Stage 1 and Stage 2 both ran on `ollama/llama3.2:1b` (27 cold calls, `3,177.3 ms` average per call).
