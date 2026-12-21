# E6: External OpenDecisions Benchmark

## Overview

E6 evaluates the external generalizability of Ollama2Jev
using OpenDecisions v1.0.1, an external benchmark of
2,352 typed decision tasks.

The experiment investigates whether training-free
decision inference can transform generative language
models into efficient structured decision systems,
without additional training or fine-tuning.

## Experimental Scale

| Property | Value |
|---|---:|
| Benchmark tasks | 2,352 |
| Choice tasks | 1,178 |
| Noul tasks | 586 |
| Score tasks | 588 |
| Generative models | 11 |
| Inference methods | 3 |
| Scheduled decision outcomes | 77,616 |
| Exact probability reference tasks | 129 |
| Task clusters | 2,019 |
| GPUs | 4 x NVIDIA RTX A6000 |
| Bootstrap iterations | 10,000 |
| Cluster sign-flip iterations | 100,000 |
| Publication figures | 20 |

## Research Questions

- RQ1: How does Ollama2Jev generalize to an external
  decision benchmark?
- RQ2: How does decision accuracy vary across model
  families and parameter scales?
- RQ3: How do extraction failures affect strict
  end-to-end decision accuracy?
- RQ4: How faithfully do inferred probability
  distributions represent reference distributions?
- RQ5: How do inference methods differ in calibration
  and selective prediction?
- RQ6: What computational efficiency benefits are
  obtained through single-request decision inference?

## Inference Methods

| Method | Description |
|---|---|
| Z0 | Direct generative decision baseline |
| Z1 | Candidate-wise binary probability baseline |
| Z5 | Ollama2Jev single-request decision inference |

Z5 extracts option probabilities from constrained
decision-oriented token outputs using top-logprob
information.

## Experimental Partitions

| Partition | Tasks | Outcomes |
|---|---:|---:|
| Reduced diagnostic subset | 600 | 19,800 |
| Disjoint remaining subset | 1,752 | 57,816 |
| Full external benchmark | 2,352 | 77,616 |

The reduced subset was constructed using a deterministic
group-aware stratified sampling procedure.

All 129 exact probability reference tasks were included
in the reduced subset.

The remaining experiment excluded all previously
evaluated task IDs.

The two partitions were merged in original dataset order.

Independent validation confirmed:

- Zero overlapping task IDs between partitions.
- Zero missing benchmark tasks.
- Zero duplicated task IDs within each model-method pair.
- Complete coverage of all 33 model-method combinations.
- Exact record equality between the merged results and
  their original partitions.
- Reference-label consistency.
- SHA-256 checksum integrity.

The full benchmark is the primary evaluation.

The reduced and remaining partitions are complementary
subsets, not independent replications of the full set.

## Main Results

### Overall End-to-End Performance

All scheduled outcomes are included in strict accuracy.
Invalid, incomplete and error outcomes count as incorrect.

| Method | Correct | Valid | Strict accuracy | Coverage | Conditional accuracy |
|---|---:|---:|---:|---:|---:|
| Z0 | 15,057 | 25,427 | 58.20% | 98.28% | 59.22% |
| Z1 | 14,577 | 25,725 | 56.34% | 99.43% | 56.66% |
| Z5 | 14,798 | 24,960 | 57.20% | 96.48% | 59.29% |

Each method was evaluated on 25,872 scheduled
model-task combinations.

### Model-Level Strict Accuracy

| Model | Z0 (%) | Z1 (%) | Z5 (%) |
|---|---:|---:|---:|
| Qwen3.5 0.8B | 43.11 | 46.09 | 48.30 |
| Qwen3.5 2B | 55.82 | 54.34 | 56.08 |
| Qwen3.5 4B | 66.41 | 63.61 | 67.81 |
| Qwen3.5 9B | 69.98 | 66.16 | 71.17 |
| Qwen3.8 latest | 79.12 | 79.25 | 80.40 |
| Llama3.2 1B | 32.99 | 32.87 | 37.80 |
| Llama3.2 3B | 48.55 | 47.19 | 50.26 |
| Gemma4 E2B | 60.29 | 51.57 | 50.09 |
| Gemma4 E4B | 70.32 | 65.01 | 69.47 |
| Granite4.2 3B | 54.04 | 51.66 | 50.81 |
| Granite4.2 8B | 59.52 | 62.03 | 46.98 |

### Model-Dependent Generalization

Z5 outperforms both baselines in strict accuracy for
seven of the eleven models, comprising all five Qwen
models and both Llama models.

The largest improvements over direct generation are:

- Qwen3.5 0.8B: +5.19 percentage points.
- Llama3.2 1B: +4.80 percentage points.

The largest limitations occur for:

- Gemma4 E2B: -10.20 percentage points versus Z0.
- Granite4.2 8B: -12.54 percentage points versus Z0.
- Granite4.2 8B: -15.05 percentage points versus Z1.

The findings therefore support model-dependent benefits,
rather than universal accuracy improvements.

## Statistical Validation

The analysis includes:

- Wilson confidence intervals for descriptive accuracy.
- Exact paired McNemar tests.
- Task-cluster bootstrap confidence intervals.
- Cluster-level paired sign-flip tests.
- Holm correction for multiple comparisons.

The primary strict-accuracy comparison family contains
22 paired comparisons.

Cluster-aware testing identifies six significant
improvements and four significant regressions.

Common-valid analysis identifies six significant
improvements and no significant regressions.

The common-valid analysis is conditional on successful
outputs from both methods and is not a replacement for
strict end-to-end evaluation.

## Extraction Reliability

Z5 records 912 incomplete probability extractions.

| Model | Incomplete extractions |
|---|---:|
| Granite4.2 8B | 514 |
| Gemma4 E2B | 273 |
| Granite4.2 3B | 101 |
| Gemma4 E4B | 20 |
| Llama3.2 3B | 3 |
| Llama3.2 1B | 1 |
| All five Qwen models | 0 |
| Total | 912 |

The three most affected models account for 97.37%
of all incomplete extractions.

All five Qwen models achieve complete extraction
coverage across 11,760 scheduled Z5 outcomes.

Among the 912 incomplete cases, 902 generated an
exact allowed label. Nevertheless, one or more required
label probabilities were unavailable.

The extraction audit confirms that the missing labels
remain absent after whitespace normalization and
case-insensitive matching.

These observations identify an extraction compatibility
limitation but do not establish its underlying cause.

## Probability Fidelity

The benchmark contains 129 exact reference probability
distributions.

Probability fidelity is evaluated using:

- Jensen-Shannon divergence.
- Total variation distance.
- Soft squared error.
- Cross-entropy.
- Kullback-Leibler divergence.

On paired common-valid reference tasks, Z5 improves
Jensen-Shannon divergence, total variation distance
and soft squared error for five of eleven models.

Qwen3.5 2B demonstrates improvements across all five
probability fidelity metrics, including approximately:

- 40.46% lower Jensen-Shannon divergence.
- 28.10% lower total variation distance.
- 39.25% lower soft squared error.

These results do not establish universal probability
fidelity improvements across model families.

### Reference Sensitivity Analysis

Six reference distributions omit a declared score label
while the provided probabilities already sum to one.

The primary analysis assigns zero probability to the
omitted label without modifying the original dataset.

A sensitivity analysis excludes these six items.

Across 55 model-metric comparisons, 50 preserve their
direction. The five reversals are not statistically
significant.

The reference fidelity analyses are exploratory.

## Calibration and Selective Prediction

The analysis evaluates:

- Multiclass Brier score.
- Negative log-likelihood.
- Expected calibration error.
- Area under the risk-coverage curve.
- Reliability diagrams.
- Scheduled-coverage risk.

On common-valid tasks, Z5 improves:

- Brier score for 7 of 11 models.
- Expected calibration error for 2 of 11 models.
- Negative log-likelihood for 2 of 11 models.
- Conditional AURC for 9 of 11 models.

At 90% scheduled coverage, Z5 has lower observed risk
for all nine models for which both methods can reach
the target coverage.

Gemma4 E2B and Granite4.2 8B cannot reach 90%
scheduled coverage under Z5.

Risk-coverage results are descriptive and do not
represent independently tuned deployment thresholds.

## Computational Efficiency

Z5 achieves lower median request latency than both
baselines for all eleven models.

Observed median latency speedups:

| Comparison | Speedup |
|---|---:|
| Z5 versus Z0 | 1.20x-1.44x |
| Z5 versus Z1 | 1.98x-3.56x |

The efficiency measurements include all scheduled
attempts, including unsuccessful outcomes.

These measurements characterize the experimental
hardware and software configuration and should not
be interpreted as universal deployment speedups.

## Analysis Artifacts

The analysis includes 20 publication figures covering
accuracy, subgroup performance, paired comparisons,
efficiency, extraction reliability, probability fidelity,
calibration, reference sensitivity and accuracy
decomposition.

See:

- analysis/full2352/tables/
- analysis/full2352/statistics/
- analysis/full2352/figures/
- analysis/full2352/latex/
- analysis/full2352/diagnostics/
- analysis/full2352/analysis_manifest.json
- analysis/full2352/final_analysis_manifest.json

Reduced and remaining partition analyses are retained
for experimental provenance and sensitivity analysis.

## Reproducibility

### Dataset

OpenDecisions v1.0.1

Revision:
ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe

Dataset SHA-256:
78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6

See DATASET_ATTRIBUTION.md for licensing and citation.

### Experiment Runners

- run_e6_opendecisions.py
- run_e6_reduced.py
- run_e6_remaining.py

The reduced and remaining runners implement the
partitioned protocol used for the reported E6 results.

The manifests record the original execution environment,
dataset revision, model digests, task assignments,
GPU identifiers and completion information.

### Analysis Environment

The dependency lock is available at:

analysis/requirements-lock.txt

The analysis was performed using Python 3.10.12.

### Analysis Scripts

- analyze_e6.py
- analyze_e6_probabilities.py
- analyze_e6_final.py

The scripts currently retain the original experiment
directory conventions. Reproduction requires restoring
the expected dataset and result directory structure.

### Raw Results

Raw results and large diagnostic artifacts are intended
for distribution through the E6 GitHub Release.

The planned release tag is:

e6-opendecisions-v1.0

The release is pending final licensing, privacy and
artifact-integrity checks.

## Limitations

- Performance is model-dependent.
- Strict accuracy does not universally improve.
- Probability extraction coverage varies across models.
- Conditional analyses are subject to selection effects.
- Exact reference probability evaluation is limited
  to 129 benchmark tasks.
- Probability calibration does not universally improve.
- Latency measurements depend on the experimental
  deployment environment.
- OpenDecisions has its own benchmark composition
  and annotation limitations.

## Conclusion

E6 demonstrates that Ollama2Jev provides an efficient
training-free decision inference mechanism with
external generalization benefits across selected
generative model families.

The results also establish that probability extraction
compatibility is an important determinant of reliable
end-to-end decision performance.

The principal contribution is therefore an efficient,
structured decision inference framework with measurable
model-dependent benefits and explicitly characterized
failure conditions.
