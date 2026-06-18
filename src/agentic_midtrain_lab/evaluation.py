from __future__ import annotations

from statistics import mean
from typing import Any

from .agent_runtime import replay_trajectory
from .io_utils import read_jsonl, write_json
from .memory import MemoryChunk, select_context


def run_evaluation(
    train_path: str,
    docs_path: str,
    output_path: str,
    evaluation_config: dict[str, Any],
) -> dict[str, Any]:
    records = read_jsonl(train_path)
    docs = read_jsonl(docs_path)
    tool_results = [replay_trajectory(record) for record in records]
    memory_results = evaluate_memory(docs, evaluation_config)

    summary = {
        "num_records": len(records),
        "tool_use": {
            "success_rate": average_bool(result["tool_success"] for result in tool_results),
            "avg_tool_calls": round(mean([result["tool_calls"] for result in tool_results] or [0]), 4),
            "failures": [result for result in tool_results if not result["tool_success"]],
        },
        "memory": memory_results,
    }
    write_json(output_path, summary)
    return summary


def evaluate_memory(docs: list[dict[str, Any]], evaluation_config: dict[str, Any]) -> dict[str, Any]:
    strategies = evaluation_config.get("strategies", ["full", "sliding", "summary", "retrieval", "hybrid"])
    budgets = evaluation_config.get("memory_budgets", [600, 1200])
    chunks: list[MemoryChunk] = []
    for doc in docs:
        for index, section in enumerate(doc.get("sections", [])):
            chunks.append(
                MemoryChunk(
                    id=f"{doc['id']}::{index}",
                    text=f"{section.get('heading', '')}: {section.get('text', '')}",
                    importance=0.9 if "Decision" in section.get("heading", "") else 0.5,
                )
            )

    probes = [
        {
            "query": "Which design decision reduced latency?",
            "must_include": "Schema pruning",
        },
        {
            "query": "Which section governs vendor security review?",
            "must_include": "Vendor Onboarding",
        },
    ]
    matrix: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        scores: list[float] = []
        token_use: list[int] = []
        for budget in budgets:
            for probe in probes:
                selected = select_context(chunks, probe["query"], int(budget), strategy)
                text = "\n".join(chunk.text for chunk in selected)
                scores.append(1.0 if probe["must_include"].lower() in text.lower() else 0.0)
                token_use.append(sum(chunk.tokens for chunk in selected))
        matrix[strategy] = {
            "recall": round(mean(scores or [0]), 4),
            "avg_selected_tokens": round(mean(token_use or [0]), 4),
        }
    return matrix


def average_bool(values: Any) -> float:
    items = list(values)
    if not items:
        return 0.0
    return round(sum(1 for item in items if item) / len(items), 4)

