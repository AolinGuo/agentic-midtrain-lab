# Agentic Mid-training Experiment Report

## Dataset

- Training trajectories: 5
- Domains: {'data_analysis': 1, 'document_qa': 1, 'analytics': 1, 'operations': 1, 'long_context': 1}
- Curriculum stages: {'warmup_tool_format': 1, 'multi_tool_planning': 3, 'long_context_agent': 1}

## Tool-use Evaluation

- Success rate: 1.0
- Average tool calls: 1.2
- Failure count: 0

## Long-context Memory Evaluation

| Strategy | Recall | Avg Selected Tokens |
| --- | ---: | ---: |
| full | 1.0 | 141 |
| hybrid | 1.0 | 205 |
| retrieval | 1.0 | 141 |
| sliding | 1.0 | 141 |
| summary | 0.5 | 64 |

## Recommended Resume Summary

Built an agentic mid-training simulation lab that turns seed tasks into synthetic
planning/tool-use trajectories, filters them with quality and diversity checks,
schedules data through a curriculum sampler, and evaluates tool-use plus
long-context memory strategies.

## Next Experiments

- Replace mock teacher with an API teacher model and compare generation quality.
- Run remote QLoRA SFT on the curriculum dataset and compare against base model.
- Add verifier reranking for test-time scaling ablations.

