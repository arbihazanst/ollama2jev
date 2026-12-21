# E3 — Fine-tuned System-One decision models

**Original E3-A cohort: COMPLETE (verified 2026-10-18).** In the original E3-A cohort, six native decision models were evaluated through Ollama's `/v1/systemone` interface, each on **231 public JevBench tasks**, with predeclared paired comparisons against general-purpose E1 models.

## Final benchmark

| Native model | E1 comparator | Correct / 231 | Accuracy | Delta vs E1 (pp) | Holm-adjusted p |
|---|---|---:|---:|---:|---:|
| `tev1:0.8b` | `qwen3.5:0.8b` | 140 | 60.61% | +8.66 | 0.0821 |
| `tev1:4b` | `qwen3.5:4b` | 175 | 75.76% | +4.76 | 0.2346 |
| `nimble-v3:9b` | `qwen3.5:9b` | 202 | 87.45% | +15.15 | **0.00000217** |
| `clef-flash:9b` | `qwen3.5:9b` | 190 | 82.25% | +9.96 | **0.00544** |
| `clef:27b` | `qwen3.8:latest` | 203 | 87.88% | +2.60 | 0.2379 |
| `pplx-decider:latest` | `qwen3.8:latest` | 205 | 88.74% | +3.46 | 0.2304 |

All **1,386 unique model–task evaluations** have valid successful final outcomes, with **zero final invalid responses or errors**. The `tev1:4b` raw JSONL includes 12 earlier failed attempts later retried successfully: the **latest row per task** is authoritative, rather than counting retries as new independent observations.

After Holm correction across six planned pairs, Nimble v3 9B and Clef Flash 9B have statistically significant positive differences versus their E1 comparators. The other numerical improvements should not be presented as Holm-significant.

## Protocol

For the original E3-A evaluation, the native endpoint receives one named `decision` question per request, preserving state, instructions, criteria, type, and candidate order. Choice uses the native chosen option checked against probabilities; Noul thresholds at 0.5; Score uses **argmax rubric level** rather than rounded expectation. Accuracy includes any invalid/errors in the full denominator, while calibration statistics use valid probability distributions.

## Artifacts

- [Six-model summary](results/summary/e3_model_summary.json)
- [Raw records](results/raw/)
- [E3 vs E1 paired results (CSV)](results/comparisons/e3_vs_e1_paired_comparison.csv)
- [E3 vs E1 paired results (JSON)](results/comparisons/e3_vs_e1_paired_comparison.json)
- [Native evaluation runner](scripts/run_e3_native.py)
- [Paired comparison script](scripts/compare_e3_to_e1.py)

## Verification / reproduction

Run from the repository root, with JevBench in `../jevbench/datasets/public/`:

```bash
# Recompute summaries from existing E3 results (no Ollama calls):
python experiments/03_finetuned_decision_models/scripts/run_e3_native.py --summary-only

# Recompute six paired comparisons:
python experiments/03_finetuned_decision_models/scripts/compare_e3_to_e1.py

# Optional: reproduce inference with required model tags installed:
python -u experiments/03_finetuned_decision_models/scripts/run_e3_native.py --timeout 240 --retries 1
```

**Limitation:** This is a comparison of deployed inference pipelines, **not a causal estimate of fine-tuning alone**. Model training, checkpoint precision, prompt formatting, runtime, and probability generation differ. The exact inference tag is `pplx-decider:latest` (not `pplx-decider:27b`). Report benchmark exposure risk and model licensing conditions. [Native API documentation](https://docs.ollama.com/api/systemone).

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

- [Consolidated inventory](consolidated/inventory_summary.json)
- [Model registry](consolidated/model_registry.json)
- [Primary leaderboard](consolidated/leaderboard_primary.csv)
- [Leader separability](consolidated/leader_separability.json)
- [Publication artifacts](publication/README.md)

<!-- E3-EXPANSION-END -->
