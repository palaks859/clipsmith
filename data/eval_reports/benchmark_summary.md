# ClipSmith Multi-Source Evaluation Benchmark

- **Sources Evaluated:** 15
- **Hybrid vs. Cloud-Only Cost Savings:** 80.9%
- **Hybrid vs. Cloud-Only Latency Reduction:** 23.1%
- **Grounding Verification Pass Rate:** 100.0%

| Mode | Stage 1 | Stage 2 | Mean Top-1 | Top-3 Overlap | Latency (ms) | Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| local-only | 204 | 0 | 3.57 | 0.38 | 46277.4 | $0.000000 |
| cloud-only | 0 | 204 | 3.50 | 1.00 | 75691.7 | $0.020521 |
| hybrid | 204 | 38 | 3.21 | 0.37 | 58179.9 | $0.003912 |
