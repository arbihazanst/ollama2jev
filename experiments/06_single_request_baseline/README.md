# E1B: Single-Request Decision Baseline

**Status: COMPLETE.**

## Objective

Evaluate whether single-request letter-based probability
extraction provides a useful alternative to direct-label
generation and candidate-wise binary scoring.

## Experimental design

- Dataset: 231 public JevBench tasks.
- Checkpoints: 11 general-purpose Ollama models.
- Methods: Z0, Z1 and Z5.
- Scheduled and recorded outcomes: 7,623.
- Full-run raw files: 33.

Z0 uses direct-label generation.
Z1 uses candidate-wise conditional binary scoring.
Z5 uses single-request letter-based probability extraction.

## Overall results

| Method | Attempts | Correct | Strict accuracy | Coverage |
|---|---:|---:|---:|---:|
| Z0 | 2,541 | 1,726 | 67.93% | 99.06% |
| Z1 | 2,541 | 1,673 | 65.84% | 99.92% |
| Z5 | 2,541 | 1,570 | 61.79% | 93.03% |

Strict accuracy retains unsuccessful outcomes in
the scheduled denominator.

## Common-valid probability analysis

The common-valid comparison contains 2,364 matched
model-task outcomes.

| Metric | Z1 | Z5 |
|---|---:|---:|
| Accuracy | 64.09% | 66.41% |
| Brier score | 0.4959 | 0.4850 |
| Negative log-likelihood | 0.9444 | 1.1420 |
| ECE (10 bins) | 0.0894 | 0.1555 |
| Conditional AURC | 0.2146 | 0.1821 |

The results show mixed probability-quality effects.

## Extraction coverage

Z5 produces 177 incomplete decisions:

| Checkpoint | Incomplete decisions |
|---|---:|
| Granite 4.2 8B | 82 |
| Gemma E2B | 50 |
| Granite 4.2 3B | 29 |
| Gemma E4B | 16 |
| Total | 177 |

All five Qwen and both Llama checkpoints achieve
complete Z5 extraction coverage.

Tokenizer eligibility and runtime top-logprob coverage
are distinct properties. Tokenizer eligibility alone
does not guarantee that every required label appears
among returned token alternatives.

## Verified tokenizer eligibility

The tokenizer audit covers 11 checkpoints
and six candidate labels (A-F), yielding
66 model-label combinations.

| Audit property | Result |
|---|---:|
| Audited checkpoints | 11 |
| Candidate labels | 6 |
| Model-label combinations | 66 |
| Unique exact vocabulary IDs | 66/66 |
| Required label observations | 9,339 |
| Exact top-k observations | 8,971 |
| Missing label instances | 368 |
| Missing instances with case/space variants | 0 |

All audited labels have unique exact vocabulary
representations and are observed during inference.

Nevertheless, runtime top-k extraction does not
always expose every required label.

The 368 missing label instances occur across
177 incomplete Z5 decisions. No missing instance
is recovered through the audited case or
whitespace matching.

These observations distinguish vocabulary
eligibility from runtime extraction coverage.
They do not establish the underlying causal
mechanism responsible for missing alternatives.

- [Tokenizer audit CSV](results/validation/tokenizer_verified/tokenizer_audit.csv)
- [Tokenizer audit JSON](results/validation/tokenizer_verified/tokenizer_audit.json)

## Statistical analysis

The archived analysis includes paired McNemar tests
with Holm adjustment and family-cluster bootstrap
intervals using 10,000 replicates.

The pooled Z1-minus-Z5 strict-accuracy difference is
4.05 percentage points, with a family-bootstrap
95% interval of -0.34 to 8.30 percentage points.

On common-valid outcomes, the corresponding difference
is -2.33 percentage points, with a 95% interval
of -4.59 to -0.26 percentage points.

Common-valid results are conditional on extraction
success and do not replace strict accuracy.

## Reproducibility artifacts

- [Full-run raw records](results/overnight/)
- [Analysis report](results/analysis/analysis_report.txt)
- [Overall metrics](results/analysis/overall_metrics.json)
- [Common-valid metrics](results/analysis/overall_common.json)
- [Paired statistical tests](results/analysis/mcnemar_holm.csv)
- [Family bootstrap](results/analysis/family_bootstrap.csv)
- [Missing-label audit](results/analysis/missing_label_audit.json)
- [Risk-coverage analysis](results/analysis/risk_coverage.json)
- [Tokenizer validation](results/validation/tokenizer_verified/)
- [Analysis manifest](results/analysis/analysis_manifest.json)
- [Experiment scripts](scripts/)

## Relationship to E6

E1B evaluates Z0, Z1 and Z5 on JevBench.
E6 extends the comparison to 2,352 external
OpenDecisions tasks.

The experiments support model-dependent trade-offs
rather than universal superiority of one inference method.

E1B is a separate rerun and must not be confused with
the historical E1 or E2 results.
