# ClipSmith Multi-Source Evaluation Benchmark

- **Sources Evaluated:** 15
- **Hybrid vs. Cloud-Only Cost Savings:** 100.0%
- **Hybrid vs. Cloud-Only Latency Reduction:** 100.0%
- **Grounding Verification Pass Rate:** 100.0%

| Mode | Stage 1 | Stage 2 | Mean Top-1 | Top-3 Overlap | Latency (ms) | Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| local-only | 204 | 0 | 3.51 | 0.33 | 45312.1 | $0.000000 |
| cloud-only | 0 | 204 | 3.57 | 1.00 | 57879.7 | $0.020474 |
| hybrid | 204 | 37 | 3.29 | 0.36 | 1.7 | $0.000000 |
