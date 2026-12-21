<p align="center"><img src="assets/Ollama2Jev.png" alt="Ollama2Jev" width="100%"></p>

<div align="center">

# Ollama2Jev: Bridging Generative Language Models and System-One Decision Inference

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square)](LICENSE)
[![Backend](https://img.shields.io/badge/backend-Ollama-green?style=flat-square)](src/llm2jev/backend/ollama)
[![Experiments](https://img.shields.io/badge/experiments-E1--E6%20complete-success?style=flat-square)](experiments/README.md)

**A training-free backend for structured Choice, Noul, and Score inference using an already installed Ollama-served generative checkpoint.**

</div>

> **Project relationship:** Ollama2Jev extends the independently released [Yinsongxu/LLM2Jev](https://github.com/Yinsongxu/LLM2Jev) implementation. Existing binary-question compilation, prompt rendering, normalization, and typed assembly are retained; the new Ollama binary backend extracts exact lowercase `yes`/`no` scores from first-position top-20 log-probabilities. This is an independent research extension, not an official upstream project.

## What the bridge does

An Ollama model already installed for text generation can be invoked for a deterministic one-token scoring request (`logprobs=true`, `top_logprobs=20`). Ollama2Jev derives the conditional score `P(yes | {yes, no})` when both exact verbalizers are present and passes the ordered scores to the existing LLM2Jev typed assembler. Missing verbalizers produce explicit coverage failures. No second decision-specialized checkpoint or training step is required for this pathway.

## Completed experiments (E1–E6, including E1B)

| Phase | Scope | Main evidence | Status |
|---|---|---|---|
| [E1](experiments/01_general_llm_benchmark/README.md) | 11 general-purpose models × 231 public JevBench tasks | 2,538/2,541 typed attempts completed; best Qwen3.8 27B: 197/231 (85.28%) | Complete |
| [E1B](experiments/06_single_request_baseline/README.md) | 11 models × 231 JevBench tasks × 3 methods | 7,623 recorded outcomes; strict accuracy Z0 67.93%, Z1 65.84%, Z5 61.79%; model-dependent extraction coverage | Complete |
| [E2](experiments/02_zero_shot_ablation/README.md) | Direct-label Z0 versus conditional Z1 and archived scoring ablations | Z0 1,722/2,541 (67.77%) versus Z1 1,648/2,541 (64.86%); model-dependent trade-offs | Complete |
| [E3](experiments/03_finetuned_decision_models/README.md) | 20 native System-One checkpoint configurations × 231 tasks | 4,602/4,620 successful; highest observed accuracy: Nemotron 3.5 Decision, 210/231 (90.91%) | Complete |
| [E4](experiments/04_backend_fidelity/README.md) | E4A numerical audit; E4B 11 Ollama–Transformers nominal pairs × 231 tasks × 3 repetitions | 7,617/7,623 valid pairs; 27,987 paired binary candidates; 87.71% valid-pair-weighted typed agreement | Complete |
| [E5](experiments/05_deployment_audit/README.md) | 11 installed tags, five Qwen generation/scoring verifications across archived runs, six pairwise storage audits | Five model configurations verified; additional pairwise specialized blob content 0.78–18.78 GiB | Complete |
| [E6](experiments/07_external_benchmark/README.md) | 11 generative models × 2,352 OpenDecisions tasks × 3 inference methods | 77,616 recorded outcomes; Z5 outperforms both baselines for 7/11 models; model-dependent extraction limitations; lower median latency for all 11 models | Complete |

### E5: same-checkpoint verification

Successful archived dual-use records cover **all five** general-purpose Qwen configurations:

| Model tag | Ordinary generation | Exact `yes`/`no` binary scoring | Stable tag, digest and inventory |
|---|---|---|---|
| `qwen3.5:0.8b` | Pass | Pass | Yes |
| `qwen3.5:2b` | Pass | Pass | Yes |
| `qwen3.5:4b` | Pass | Pass | Yes |
| `qwen3.5:9b` | Pass | Pass | Yes |
| `qwen3.8:latest` (27B) | Pass | Pass | Yes |

The successful observations were recorded **across 20 and 22 October 2026 (UTC)**. The [20 October run](experiments/05_deployment_audit/outputs/dual_use_corrected/probe_events.json) passed 9B and 27B. The [22 October consolidated run](experiments/05_deployment_audit/outputs/dual_use_all_qwen_20261023/probe_events.json) passed 0.8B, 2B, 4B and 9B; its 27B attempt timed out despite the earlier successful verification. **Do not describe this as a single uninterrupted five-for-five successful batch.** These probes verify generation and first-position binary probability extraction, **not** five additional 231-task JevBench evaluations or complete typed assembler runs.

The six manifest-based comparisons show **0.78–18.78 GiB** of content-addressed specialized checkpoint blobs not referenced by the respective paired general-purpose checkpoint. This is **not** a controlled measurement of global disk reclamation, accelerator memory saved, training-time savings, or deployment latency. E5 used Ollama 0.40.5; E1–E4 used Ollama 0.35.0.

## Inference architecture

```text
Existing LLM2Jev: JevRequest → binary compiler → prompt renderer
                                                |
Ollama2Jev:                         OllamaBackend → Ollama /api/chat
                                                → 1-token top-20 logprobs
                                                → exact yes/no extraction
                                                → conditional P(yes)
                                                |
Existing LLM2Jev:                    typed assembly → Choice / Noul / Score
```

## Reproducibility

All committed evidence, scripts, denominators and caveats are indexed under [experiments/README.md](experiments/README.md). E1/E2 accuracy comparisons are *not* a controlled prompt-only effect, E3 compares deployed pipelines rather than isolating fine-tuning, and E4 does not establish identical-weight logit equivalence. Latency comparisons are observational. E5 supports checkpoint reuse feasibility, not measured resource savings.

<!--
## Citation and DOI

Software citation metadata is provided in [`CITATION.cff`](CITATION.cff). **This repository has no registered software DOI yet.** To obtain one, connect the repository to [Zenodo](https://zenodo.org/), enable GitHub archiving and publish a release from the `ollama2jev` branch. Zenodo assigns a DOI after archiving. Add the actual DOI badge and version-specific citation once registered; do not cite a guessed DOI.
-->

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

- [Consolidated inventory](experiments/03_finetuned_decision_models/consolidated/inventory_summary.json)
- [Model registry](experiments/03_finetuned_decision_models/consolidated/model_registry.json)
- [Primary leaderboard](experiments/03_finetuned_decision_models/consolidated/leaderboard_primary.csv)
- [Leader separability](experiments/03_finetuned_decision_models/consolidated/leader_separability.json)
- [Publication artifacts](experiments/03_finetuned_decision_models/publication/README.md)

<!-- E3-EXPANSION-END -->

<!-- E6-START -->

## E6: External OpenDecisions benchmark

E6 extends the evaluation beyond JevBench using
OpenDecisions v1.0.1.

### Experimental scale

| Property | Value |
|---|---:|
| External benchmark tasks | 2,352 |
| Generative language models | 11 |
| Inference methods | 3 |
| Recorded decision outcomes | 77,616 |
| Exact probability reference tasks | 129 |
| Task clusters | 2,019 |
| Publication figures | 20 |

### Overall results

| Method | Strict accuracy | Coverage | Conditional accuracy |
|---|---:|---:|---:|
| Z0: Direct generation | 58.20% | 98.28% | 59.22% |
| Z1: Candidate-wise scoring | 56.34% | 99.43% | 56.66% |
| Z5: Single-request inference | 57.20% | 96.48% | 59.29% |

Strict accuracy includes all scheduled outcomes,
including unsuccessful decisions.

### Principal findings

- Z5 outperforms both baselines in strict accuracy
  for seven of eleven models.
- All five Qwen models achieve complete Z5 extraction
  coverage across 11,760 scheduled outcomes.
- Cluster-aware testing identifies six significant
  strict-accuracy improvements and four regressions.
- Probability fidelity and calibration benefits
  are model-dependent.
- Z5 achieves lower median request latency than both
  baselines for all eleven models.
- Median latency speedups range from 1.20x to 1.44x
  versus Z0 and 1.98x to 3.56x versus Z1.
- Extraction compatibility remains a limitation,
  particularly for selected Gemma and Granite models.

These findings support efficient training-free
decision inference with model-dependent benefits,
rather than universal accuracy improvements.

### E6 documentation

- [Experiment methodology and results](experiments/07_external_benchmark/README.md)
- [Publication figures](experiments/07_external_benchmark/FIGURES.md)
- [Figure contact sheet](experiments/07_external_benchmark/analysis/full2352/E6_Publication_Contact_Sheet.png)
- [Statistical results](experiments/07_external_benchmark/analysis/full2352/statistics/)
- [Reproducibility manifests](experiments/07_external_benchmark/manifests/)
- [Dataset attribution and licensing](experiments/07_external_benchmark/DATASET_ATTRIBUTION.md)

<!-- E6-END -->
