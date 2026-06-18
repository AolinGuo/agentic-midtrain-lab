# JD Alignment

This project is designed to show practical research engineering ability for an
agentic foundation model mid-training role without requiring local foundation model
hosting.

## Large-scale Data Systems and Synthetic Data

- Converts seed tasks into structured JSONL training records.
- Generates planning, tool-use, reflection, and final-answer trajectories.
- Applies quality scoring, tool-alignment checks, and near-duplicate filtering.
- Produces curriculum-ready datasets for remote LoRA/QLoRA SFT.

## Data Scaling and Model Collapse Awareness

- Supports real/synthetic mixture experiments by swapping input JSONL files.
- Records quality, diversity, domain, difficulty, and tool-count metadata.
- Makes it possible to compare synthetic-only, real-only, and mixed curricula.

## Long Context and Context Management

- Includes long-context document probes and memory strategies:
  full context, sliding window, summary, retrieval, and hybrid.
- Reports recall and token-budget metrics per strategy.
- Provides a place to add RULER-style or LongBench-style tasks later.

## Agent and Tool-use Ability

- Represents agent trajectories as plans plus typed tool calls.
- Replays tool calls with a small local executor for SQL, file search, and arithmetic.
- Tracks tool success rate and average tool calls as evaluation metrics.

## Next-generation Training Paradigms

- Includes remote-GPU LoRA/QLoRA configs for baseline, curriculum, and long-context SFT.
- Leaves a clear extension path for self-refine, verifier reranking, and test-time scaling.
- Separates data generation, filtering, training, and evaluation so each part can be ablated.

