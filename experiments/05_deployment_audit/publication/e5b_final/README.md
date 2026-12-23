# E5: Deployment Efficiency and Mixed-Workload Evaluation

## Controlled resource measurements

- Three Qwen3.5-D3 model pairs: 2B, 4B, and 9B
- NVIDIA RTX A6000, Ollama 0.40.24
- Context length: 4096
- Five repetitions per deployment strategy
- 30/30 valid trials
- 120/120 successful requests
- No unrelated GPU processes during workloads
- VRAM savings: 54.3%-63.6%
- Physical storage savings: 54.6%-63.7%

GPU discovery activity was recorded before inference began.
The selected GPU was exclusively allocated during inference
on a shared physical server.

## Mixed-workload evaluation

- Six model pairs
- Three repetitions per deployment strategy
- 36 completed blocks
- 8,316 generation-decision cycles
- 16,632 successful logical requests
- Zero observed model residency removals
- Zero blocks with reported partial GPU residency

The workload alternated generation and decision requests
sequentially under shared GPU conditions.

A post-hoc sensitivity analysis using the first two repetitions
confirmed the direction of the principal performance findings.

## Interpretation

Shared deployment reduces disk and VRAM requirements.
Separate native decision models provide faster decision inference
and greater mixed-workload throughput.

Results are specific to the evaluated checkpoints, quantizations,
hardware, and serving settings.

## Contents

- data/: Experimental evidence and metadata
- tables/: Aggregated results
- figures/: Vector PDF publication figures

Analysis script: experiments/05_deployment_audit/analyze_e5b_final.py

Requirements: Python, NumPy, and Matplotlib.
