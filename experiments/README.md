# Ollama2Jev — Experimental evaluation

**Status: E1–E6, including E1B, COMPLETE (21 December 2026).** Committed results are on the [`ollama2jev` branch](https://github.com/arbihazanst/ollama2jev/tree/ollama2jev). Different experiments answer different systems and evaluation questions; their denominators must not be combined.

## Experiment matrix

| Phase | Scope | Result | Detailed report |
|---|---|---|---|
| E1 | 11 general-purpose Ollama configurations × 231 public JevBench tasks (2,541 attempts) | 2,538 valid decisions; best Qwen3.8 27B 197/231 (85.28%) | [E1](01_general_llm_benchmark/README.md) |
| E1B | 11 models × 231 JevBench tasks × 3 methods | 7,623 recorded outcomes; Z0 67.93%, Z1 65.84%, Z5 61.79% strict accuracy | [E1B](06_single_request_baseline/README.md) |
| E2 | Same 11 models: Z0 direct generation; Z1 conditional scoring; offline Z2/Z3/Z4 replays | Z0 67.77% pooled accuracy vs Z1 64.86%; effects depend on model | [E2](02_zero_shot_ablation/README.md) |
| E3 | 20 native System-One configurations × 231 tasks | 4,602/4,620 successful; Nemotron 3.5 Decision 210/231 (90.91%) | [E3](03_finetuned_decision_models/README.md) |
| E4A | Algebraic reconstruction from 9,327 archived E1 binary candidate attempts | 9,324 covered, 3 uncovered, exact arithmetic at saved precision | [E4](04_backend_fidelity/README.md) |
| E4B | 11 nominal Ollama–Transformers pairs × 231 tasks × 3 repetitions | 7,617 valid / 7,623 attempted paired decisions; 27,987 paired binary candidates; 87.71% typed agreement | [E4](04_backend_fidelity/README.md) |
| E5 | 11 installed tags; 5 Qwen model dual-use verifications across runs; 6 manifest storage pairs | All five general-purpose model tags have successful archived same-checkpoint generation/scoring records; 0.78–18.78 GiB extra pairwise specialized blob content | [E5](05_deployment_audit/README.md) |
| E6 | 11 generative models × 2,352 OpenDecisions tasks × 3 methods | 77,616 recorded outcomes; model-dependent accuracy and extraction; lower Z5 median latency for all 11 models | [E6](07_external_benchmark/README.md) |


## E5 provenance and verification

The following five Qwen configurations each passed archived generation and first-position binary-scoring checks using unchanged served tags, SHA-256 model digests and installed-tag sets: `qwen3.5:0.8b`, `qwen3.5:2b`, `qwen3.5:4b`, `qwen3.5:9b`, and `qwen3.8:latest` (27B).

- [20 October 2026 corrected-run probe events](05_deployment_audit/outputs/dual_use_corrected/probe_events.json): 9B and 27B pass.
- [22 October 2026 consolidated-run probe events](05_deployment_audit/outputs/dual_use_all_qwen_20261023/probe_events.json): 0.8B, 2B, 4B and 9B pass; the 27B request times out in this batch, but its earlier verification passes.
- [Separate small-model verification](05_deployment_audit/outputs/dual_use_small_models/probe_events.json): successful 0.8B and 4B records.

**Interpretation:** all five configurations have successful archived verification, **not** five successes in one uninterrupted batch. E5 probes the required serving interfaces but is **not** another full typed JevBench benchmark. E1–E4 used Ollama 0.35.0, E5 used Ollama 0.40.5. Six pairwise specialized-model blob differences range from 0.78 to 18.78 GiB and cannot be read as physical disk or GPU-memory savings.

## Important boundaries

- **E1:** Strict model-level accuracy counts all 231 attempts as the denominator; Granite 4.2 8B has three missing-verbalizer cases.
- **E2:** Z0 and Z1 differ in prompt and elicitation, not solely the probability readout. Qwen3.8 27B's +6.93 pp Z1 advantage is not Holm-significant; Qwen3.5 4B and 9B have statistically supported Z0 advantages. Z2–Z4 are offline replays.
- **E1B:** Strict and common-valid accuracy answer different questions. Tokenizer eligibility does not guarantee runtime extraction coverage.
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

## Expanded native decision benchmark

**Status: COMPLETE.**

The final consolidated E3 benchmark evaluates 20 native
System-One checkpoint configurations on the same
231 public JevBench tasks.

| Cohort | Checkpoints | Recorded | Successful |
|---|---:|---:|---:|
| E3-A: Original native models | 6 | 1,386 | 1,386 |
| E3-B: Initial Apple MLX | 5 | 1,155 | 1,155 |
| E3-C: Japan CUDA | 6 | 1,386 | 1,386 |
| E3-D: Final Apple MLX | 3 | 693 | 675 |
| **Total E3** | **20** | **4,620** | **4,602** |

All 4,620 scheduled model-task outcomes are recorded.
Of these, 4,602 are successful (99.61% coverage),
18 are errors, and none are classified as invalid.

All 18 errors belong to `autotrust-jev:9b-nvfp4`.
Strict accuracy retains the full 231-task denominator.

Together, E1 and E3 cover 31 deployed checkpoint
configurations and 7,161 model-task attempts,
including 7,140 successful outcomes.

These combined counts describe experimental scope,
not independent statistical observations.

### Final native decision leaderboard

| Native checkpoint | Correct / 231 | Strict accuracy |
|---|---:|---:|
| `nemotron-3.5-decision:e3-b8192` | 210/231 | 90.91% |
| `pplx-decider:latest` | 205/231 | 88.74% |
| `clef:27b` | 203/231 | 87.88% |
| `nimble-v3:9b` | 202/231 | 87.45% |
| `d3:9b` | 191/231 | 82.68% |
| `pplx-decider-flash:4b` | 191/231 | 82.68% |
| `clef-flash:9b` | 190/231 | 82.25% |
| `d3:4b` | 189/231 | 81.82% |
| `strands-decider:2b-mxfp8` | 183/231 | 79.22% |
| `d3.1-nano:2b` | 179/231 | 77.49% |
| `d1:2b` | 177/231 | 76.62% |
| `kev:4b-mlx-bf16` | 175/231 | 75.76% |
| `tev1:4b` | 175/231 | 75.76% |
| `d3:2b` | 174/231 | 75.32% |
| `d1-omni:2b` | 173/231 | 74.89% |
| `d1:3b` | 173/231 | 74.89% |
| `autotrust-jev:9b-nvfp4` | 161/231 | 69.70% |
| `tev1:0.8b` | 140/231 | 60.61% |
| `d1-omni:latest` | 133/231 | 57.58% |
| `laya:421m-typed-decisions-mlx-fp16` | 124/231 | 53.68% |

Nemotron 3.5 Decision achieves the highest observed
strict accuracy: 210/231 (90.91%).

The reported Holm-adjusted pairwise analysis identifies
13 significant advantages and six nonsignificant
comparisons against other native checkpoints.

The highest observed accuracy does not establish
universal statistical superiority.

### Interpretation and reproducibility

E3 compares deployed inference pipelines rather than
isolating the causal effect of fine-tuning.

Latency and hardware efficiency measurements are
deployment-specific and are not controlled
cross-platform comparisons.

- [Consolidated inventory](03_finetuned_decision_models/consolidated/inventory_summary.json)
- [Model registry](03_finetuned_decision_models/consolidated/model_registry.json)
- [Primary leaderboard](03_finetuned_decision_models/consolidated/leaderboard_primary.csv)
- [Leader separability](03_finetuned_decision_models/consolidated/leader_separability.json)
- [Publication artifacts](03_finetuned_decision_models/publication/README.md)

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
