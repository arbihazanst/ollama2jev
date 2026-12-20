# E3-B: Apple Silicon MLX Benchmark

## Experimental environment

- Hardware: Apple MacBook Air M5
- Unified memory: 16 GB
- Storage: 512 GB
- Backend: Ollama MLX
- Ollama versions: 0.40.24 and 0.40.25
- Dataset: Public JevBench, 231 tasks
- Choice: 139 tasks
- Noul: 74 tasks
- Score: 18 tasks
- Protocol: e3-native-systemone-v1
- Endpoint: /v1/systemone
- Keep-alive: 10 minutes
- Execution: Sequential model loading

## Results

| Model | Correct | Accuracy | Warm P50 (ms) |
|---|---:|---:|---:|
| PPLX Decider Flash 4B | 191/231 | 82.68% | 177.65 |
| Strands Decider 2B | 183/231 | 79.22% | 60.51 |
| D3.1 Nano 2B | 179/231 | 77.49% | 74.94 |
| KEV 4B | 175/231 | 75.76% | 195.39 |
| Laya 421M | 124/231 | 53.68% | 29.60 |

All 1,155 model-task records passed task-ID,
request-hash and response-status checks.
All five raw result files passed SHA-256 verification.

## Context-window analysis

| Model | All (231) | Below limit (194) | Saturated (37) | Hard (111) | Hard below limit (74) |
|---|---:|---:|---:|---:|---:|
| D3.1 Nano | 77.49% | 84.02% | 43.24% | 54.05% | 59.46% |
| KEV | 75.76% | 81.44% | 45.95% | 54.05% | 58.11% |
| Laya | 53.68% | 59.28% | 24.32% | 27.03% | 28.38% |
| PPLX Flash | 82.68% | 87.63% | 56.76% | 63.96% | 67.57% |
| Strands | 79.22% | 81.96% | 64.86% | 61.26% | 59.46% |

Subsets are defined by Laya's reported input-token
counts relative to its 1,024-token context limit.

All 37 saturated tasks belong to the hard split.
The matched hard-task comparison reduces Laya's
observed accuracy difference to 4.06 percentage points.

Context saturation is not proof of truncation.
Task difficulty and context length remain confounded.
These comparisons are descriptive.

## Artifacts

- [Raw records](raw/)
- [Model metadata](metadata/)
- [Aggregate summary](summary/e3_model_summary.json)
- [Validation evidence](validation/)
- [Matched context analysis](analysis/matched_context_subsets.csv)
- [Matched subset task IDs](analysis/context_subset_ids.json)

## Limitations

- Cross-platform latency is not a controlled comparison.
- Model sizes, precision and architectures differ.
- Runtime truncation behavior requires further verification.
- Calibration metrics require independent recomputation.
- Supplementary paired significance tests remain pending.
