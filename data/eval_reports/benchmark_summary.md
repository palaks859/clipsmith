# ClipSmith Multi-Source Evaluation Benchmark

- **Sources Evaluated:** 15
- **Hybrid vs. Cloud-Only Cost Savings:** 66.3%
- **Hybrid vs. Cloud-Only Latency Reduction:** 58.2%
- **Grounding Verification Pass Rate:** 100.0%

| Mode | Stage 1 | Stage 2 | Mean Top-1 | Top-3 Overlap | Latency (ms) | Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| local-only | 204 | 0 | 3.73 | 1.00 | 204.0 | $0.000000 |
| cloud-only | 0 | 204 | 3.93 | 1.00 | 2404.3 | $0.016129 |
| hybrid | 204 | 68 | 3.93 | 1.00 | 1005.4 | $0.005430 |
