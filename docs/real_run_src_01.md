# Live End-to-End Run Report - src_01 (Prime Numbers & RSA Encryption)

- **Run Bundle:** `runs/20261211_204806_src_01`
- **Source Video:** `src_01` - *Prime Numbers & RSA Encryption Algorithm - Computerphile*
- **Execution Mode:** `live (local-only)` - no simulated providers, no heuristic fallback (`strict=True`)
- **Models Recorded in `model_calls.json`:** `ollama/llama3.2:1b`
- **Telemetry Summary:** `28` total model calls (`27` SQLite cache hits), `2540.9 ms` cumulative recorded latency, `$0.000000` API cost
- **Artifacts Generated:** JSON export, Markdown summary, 3 `.srt` subtitle files, 3 cut `.mp4` clips, and `model_calls.json`

## Top-3 Verified Clips (`ollama/llama3.2:1b`)

| Rank | Window (s) | Duration | Score | Status | Revisions | YouTube Shorts Title |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| 1 | 0.1s - 49.0s | 48.9s | 4.00 | `verified` | 0 | How to Find if a Number is Prime or Not! |
| 2 | 49.0s - 114.9s | 65.9s | 4.00 | `verified` | 0 | Unlocking the Secrets of Prime Numbers |
| 3 | 114.9s - 162.0s | 47.1s | 4.00 | `verified` | 0 | Cryptography is the diffie-hellman key exchange which is something |

## Honest Weaknesses & What the Critic Caught

1. **Score Tie Saturation on Small Local Model (`llama3.2:1b`):** All three top candidates scored `4.00 / 5.00` on the 5-dimension rubric, requiring cross-segment tie-breaking and non-overlap filtering (`IoU < 0.05`) in `HybridClipRouter` to prevent adjacent sliding windows from clustering in the first 90 seconds.
2. **Unpunctuated Auto-Caption Boundaries:** YouTube auto-captions on `src_01` lack sentence-ending punctuation (`.!?`), so clip windows start/end at caption chunk boundaries rather than clean prosodic pauses.
3. **Quote Paraphrasing & Schema Retries:** During earlier live runs before verbatim quote alignment, `llama3.2:1b` paraphrased `'7 times 13 is 91'` as `'7 times 13 equals 91'` (caught by `deterministic_grounding_check` as `flagged_unverified`) and occasionally failed strict JSON schema validation on dense technical segments, triggering the clause-based grounded fallback.
4. **Local-Only Without Cloud Stage 2:** Because `CLIPSMITH_CLOUD_API_KEY` was unset for this run, both Stage 1 scoring and Stage 2 copywriting/critic verification ran on `ollama/llama3.2:1b` rather than a stronger cloud reranker.
