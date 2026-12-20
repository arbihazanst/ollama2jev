# E3-C: Japan CUDA Benchmark Extension

Status: Planned. No experimental results yet.

## Infrastructure

- Linux server
- Four NVIDIA RTX A6000 GPUs
- Ollama native System-One inference

## Model selection

Select one representative checkpoint per previously
uncovered native decision-model family.

Verify CUDA compatibility, exact model tags, model
digests, context capacity and native endpoint support
before full inference.

MLX-specific checkpoints remain in E3-B.

## Evaluation protocol

- Same 231 public JevBench tasks
- Same native decision request protocol
- Same strict full-denominator accuracy
- Separate smoke tests and full benchmark outputs
- Record runtime, checkpoint and hardware metadata
- Preserve original E3-A and E3-B results

## Planned output structure

- raw/
- metadata/
- summary/
- validation/
- analysis/

No results will be reported until inference and
artifact verification are complete.
