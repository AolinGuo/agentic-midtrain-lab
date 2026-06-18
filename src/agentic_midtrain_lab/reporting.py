from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .io_utils import read_json, read_jsonl


def build_report(
    train_path: str,
    eval_path: str,
    output_path: str,
) -> str:
    records = read_jsonl(train_path)
    eval_summary = read_json(eval_path)
    domain_counts = Counter(record.get("domain", "unknown") for record in records)
    stage_counts = Counter(record.get("curriculum", {}).get("stage", "none") for record in records)

    lines = [
        "# Agentic Mid-training Experiment Report",
        "",
        "## Dataset",
        "",
        f"- Training trajectories: {len(records)}",
        f"- Domains: {dict(domain_counts)}",
        f"- Curriculum stages: {dict(stage_counts)}",
        "",
        "## Tool-use Evaluation",
        "",
        f"- Success rate: {eval_summary['tool_use']['success_rate']}",
        f"- Average tool calls: {eval_summary['tool_use']['avg_tool_calls']}",
        f"- Failure count: {len(eval_summary['tool_use']['failures'])}",
        "",
        "## Long-context Memory Evaluation",
        "",
        "| Strategy | Recall | Avg Selected Tokens |",
        "| --- | ---: | ---: |",
    ]
    for strategy, metrics in eval_summary.get("memory", {}).items():
        lines.append(
            f"| {strategy} | {metrics['recall']} | {metrics['avg_selected_tokens']} |"
        )
    lines.extend(
        [
            "",
            "## Recommended Resume Summary",
            "",
            (
                "Built an agentic mid-training simulation lab that turns seed tasks into "
                "synthetic planning/tool-use trajectories, filters them with quality and "
                "diversity checks, schedules data through a curriculum sampler, and evaluates "
                "tool-use plus long-context memory strategies."
            ),
            "",
            "## Next Experiments",
            "",
            "- Replace mock teacher with an API teacher model and compare generation quality.",
            "- Run remote QLoRA SFT on the curriculum dataset and compare against base model.",
            "- Add verifier reranking for test-time scaling ablations.",
        ]
    )
    report = "\n".join(lines) + "\n"
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")
    return report

