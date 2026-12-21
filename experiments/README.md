# Ollama2Jev — Experimental evaluation

**Status: E1–E5 COMPLETE (26 October 2026).** Committed results are on the [`ollama2jev` branch](https://github.com/arbihazanst/ollama2jev/tree/ollama2jev). Different experiments answer different systems and evaluation questions; their denominators must not be combined.

## Experiment matrix

| Phase | Scope | Result | Detailed report |
|---|---|---|---|
| E1 | 11 general-purpose Ollama configurations × 231 public JevBench tasks (2,541 attempts) | 2,538 valid decisions; best Qwen3.8 27B 197/231 (85.28%) | [E1](01_general_llm_benchmark/README.md) |
| E2 | Same 11 models: Z0 direct generation; Z1 conditional scoring; offline Z2/Z3/Z4 replays | Z0 67.77% pooled accuracy vs Z1 64.86%; effects depend on model | [E2](02_zero_shot_ablation/README.md) |
| E3 | 6 native specialized System-One configurations × 231 tasks | 1,386 valid outcomes; PPLX Decider 205/231 (88.74%) | [E3](03_finetuned_decision_models/README.md) |
| E4A | Algebraic reconstruction from 9,327 archived E1 binary candidate attempts | 9,324 covered, 3 uncovered, exact arithmetic at saved precision | [E4](04_backend_fidelity/README.md) |
| E4B | 11 nominal Ollama–Transformers pairs × 231 tasks × 3 repetitions | 7,617 valid / 7,623 attempted paired decisions; 27,987 paired binary candidates; 87.71% typed agreement | [E4](04_backend_fidelity/README.md) |
| E5 | 11 installed tags; 5 Qwen model dual-use verifications across runs; 6 manifest storage pairs | All five general-purpose model tags have successful archived same-checkpoint generation/scoring records; 0.78–18.78 GiB extra pairwise specialized blob content | [E5](05_deployment_audit/README.md) |

## E5 provenance and verification

The following five Qwen configurations each passed archived generation and first-position binary-scoring checks using unchanged served tags, SHA-256 model digests and installed-tag sets: `qwen3.5:0.8b`, `qwen3.5:2b`, `qwen3.5:4b`, `qwen3.5:9b`, and `qwen3.8:latest` (27B).

- [20 October 2026 corrected-run probe events](05_deployment_audit/outputs/dual_use_corrected/probe_events.json): 9B and 27B pass.
- [22 October 2026 consolidated-run probe events](05_deployment_audit/outputs/dual_use_all_qwen_20261023/probe_events.json): 0.8B, 2B, 4B and 9B pass; the 27B request times out in this batch, but its earlier verification passes.
- [Separate small-model verification](05_deployment_audit/outputs/dual_use_small_models/probe_events.json): successful 0.8B and 4B records.

**Interpretation:** all five configurations have successful archived verification, **not** five successes in one uninterrupted batch. E5 probes the required serving interfaces but is **not** another full typed JevBench benchmark. E1–E4 used Ollama 0.35.0, E5 used Ollama 0.40.5. Six pairwise specialized-model blob differences range from 0.78 to 18.78 GiB and cannot be read as physical disk or GPU-memory savings.

## Important boundaries

- **E1:** Strict model-level accuracy counts all 231 attempts as the denominator; Granite 4.2 8B has three missing-verbalizer cases.
- **E2:** Z0 and Z1 differ in prompt and elicitation, not solely the probability readout. Qwen3.8 27B's +6.93 pp Z1 advantage is not Holm-significant; Qwen3.5 4B and 9B have statistically supported Z0 advantages. Z2–Z4 are offline replays.
- **E3:** Comparisons use different model artifacts and native endpoints; they are not a controlled causal evaluation of fine-tuning.
- **E4:** E4A checks saved arithmetic; E4B measures cross-stack *deployed-system* agreement, not identical weights/token IDs. Three repetitions per task do not yield three statistically independent items.
- **E5:** Checkpoint model-tag/digest stability is verified; no full JevBench rerun, training cost, physical disk savings, GPU-memory savings, or power savings are measured.

## Reproduce archived analyses

From the repository root, with public JevBench data located at `../jevbench/datasets/public/`:

```bash
python experiments/02_zero_shot_ablation/scripts/reproduce_z2_z4_ablation.py \
  --results-dir experiments/01_general_llm_benchmark/results/raw \
  --dataset-dir ../jevbench/datasets/public \
  --out-dir experiments/02_zero_shot_ablation/results/recomputed

python experiments/03_finetuned_decision_models/scripts/run_e3_native.py --summary-only
python experiments/03_finetuned_decision_models/scripts/compare_e3_to_e1.py
python experiments/04_backend_fidelity/scripts/audit_e1_logits.py
python experiments/04_backend_fidelity/scripts/summarize_e4.py
```

E4 summary consumers should select only full model-pair raw files ending `_full_r3.jsonl` (11 full runs), excluding smaller pilots. See the detailed [E4 report](04_backend_fidelity/README.md) for exact totals and scripts. The E5 audit script and interpretation guidance are in [E5 README](05_deployment_audit/README.md).

<!-- E3-EXPANSION-START -->

## December 2026 benchmark expansion

The native System-One benchmark was expanded
on December 20, 2026.

| Cohort | Checkpoints | Evaluations | Status |
|---|---:|---:|---|
| E1: General-purpose LLMs | 11 | 2,541 | Complete |
| E3-A: Original native models | 6 | 1,386 | Complete |
| E3-B: Apple MLX extension | 5 | 1,155 | Complete |
| E3-C: Japan CUDA extension | TBD | TBD | Planned |

E1 and E3 currently cover 22 deployed checkpoints
and 5,082 model-task attempts, with 5,079 valid outcomes.
All 2,541 native E3 outcomes are valid.

### Apple Silicon MLX results

| Model | Correct | Accuracy | Warm P50 (ms) |
|---|---:|---:|---:|
| PPLX Decider Flash 4B | 191/231 | 82.68% | 177.65 |
| Strands Decider 2B | 183/231 | 79.22% | 60.51 |
| D3.1 Nano 2B | 179/231 | 77.49% | 74.94 |
| KEV 4B | 175/231 | 75.76% | 195.39 |
| Laya 421M | 124/231 | 53.68% | 29.60 |

All five MLX models completed the same 231 JevBench
tasks using the native `/v1/systemone` endpoint.
Task IDs, request hashes, response status and raw
file checksums passed verification.

Latency measurements are hardware-specific and
should not be interpreted as controlled cross-platform
performance comparisons.


<!-- E3-EXPANSION-END -->

<!-- E6-INDEX-START -->

## E6: External OpenDecisions Benchmark

**Status: COMPLETE (2026-12-21).**

E6 evaluates training-free structured decision inference
on OpenDecisions v1.0.1.

| Property | Value |
|---|---:|
| Tasks | 2,352 |
| Generative models | 11 |
| Inference methods | 3 |
| Recorded outcomes | 77,616 |
| Exact probability reference tasks | 129 |
| Task clusters | 2,019 |
| Publication figures | 20 |

The full benchmark combines a deterministic 600-task
diagnostic subset and its disjoint 1,752-task complement.

Independent validation confirmed complete task coverage,
zero partition overlap, reference-label consistency,
record equality and checksum integrity.

### Principal results

| Method | Strict accuracy | Coverage |
|---|---:|---:|
| Z0 | 58.20% | 98.28% |
| Z1 | 56.34% | 99.43% |
| Z5 | 57.20% | 96.48% |

Z5 outperforms both baselines for seven of eleven models
and achieves lower median request latency for all eleven.

Cluster-aware tests identify six significant strict-accuracy
improvements and four significant regressions.

Probability fidelity, calibration and extraction reliability
remain model-dependent.

### Documentation and artifacts

- [E6 experiment documentation](07_external_benchmark/README.md)
- [Publication figures](07_external_benchmark/FIGURES.md)
- [Statistical results](07_external_benchmark/analysis/full2352/statistics/)
- [Reproducibility manifests](07_external_benchmark/manifests/)
- [Dataset attribution](07_external_benchmark/DATASET_ATTRIBUTION.md)
- [Publication checksums](07_external_benchmark/PUBLICATION_SHA256SUMS.txt)

The full benchmark is the primary evaluation. The reduced
and remaining partitions are complementary subsets,
not independent replications.

<!-- E6-INDEX-END -->
