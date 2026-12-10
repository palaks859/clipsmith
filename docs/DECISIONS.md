# Architectural & Product Decisions

## 1. Product Positioning vs. Sentlogix Spin
Sentlogix Spin focuses on turning an episode into promo directions sized for OTT, media, and social delivery. ClipSmith targets the upstream editorial bottleneck: ingesting raw long-form episodes, detecting semantic topic shifts, discovering self-contained high-retention moments, and enforcing claim-grounded copy generation with explicit cost-per-hour routing.

## 2. Hybrid Local-First Routing Policy
Running a frontier cloud LLM over every sliding window of a 2-hour podcast is cost-prohibitive and slow. We use `ollama/llama3.2` locally as a high-recall Stage 1 filter to discard ~70% of low-signal windows at zero API cost, reserving cloud models strictly for Stage 2 re-ranking, multi-platform copy synthesis, and final claim entailment verification.

## 3. Evaluation-First Dataset Design
Before writing extraction or scoring logic, we locked 15 Creative Commons / open-license sources spanning short talks (10m), technical interviews (45-60m), lectures (60m+), and 1 noisy multi-speaker outdoor/live recording to stress-test Whisper transcription and boundary snapping.