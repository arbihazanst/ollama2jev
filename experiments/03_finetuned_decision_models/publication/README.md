# E3 Publication Artifacts

Generated from the frozen consolidated E3 results.

## Reproduce

From the repository root:

```bash
python experiments/03_finetuned_decision_models/scripts/generate_e3_publication.py

```

## Outputs

- figures/pdf: vector PDF figures
- figures/png: 600 DPI PNG figures
- tables/csv: machine-readable tables
- tables/latex: LaTeX tables using booktabs
- environment.json: package versions
- requirements.txt: pinned dependencies

F6 contains separate hardware and latency panels.
F7 contains separate D3 scaling panels.

Accuracy uses the strict task denominator.
Calibration excludes unsuccessful responses.
Matched calibration uses the common 213 Choice-Noul tasks.
Confidence intervals are pointwise cluster-bootstrap intervals.
Latency frontiers are descriptive and deployment-specific.
F8 is a qualitative synthesis of deployment audits.
