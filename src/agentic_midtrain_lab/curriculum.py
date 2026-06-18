from __future__ import annotations

from typing import Any

from .io_utils import read_jsonl, write_jsonl


def build_curriculum(
    input_path: str,
    output_path: str,
    curriculum_config: dict[str, Any],
) -> list[dict[str, Any]]:
    records = read_jsonl(input_path)
    stages = curriculum_config.get("stages", [])
    if not stages:
        stages = [{"name": "single_stage", "max_difficulty": 5, "max_context_tokens": 999999}]

    scheduled: list[dict[str, Any]] = []
    seen: set[str] = set()
    for stage_index, stage in enumerate(stages):
        max_difficulty = int(stage.get("max_difficulty", 5))
        max_context_tokens = int(stage.get("max_context_tokens", 999999))
        eligible = [
            record
            for record in records
            if record["id"] not in seen
            and int(record.get("difficulty", 1)) <= max_difficulty
            and int(record.get("context_tokens", 0)) <= max_context_tokens
        ]
        eligible.sort(key=_curriculum_key)
        for order_in_stage, record in enumerate(eligible):
            item = dict(record)
            item["curriculum"] = {
                "stage": stage.get("name", f"stage_{stage_index}"),
                "stage_index": stage_index,
                "order_in_stage": order_in_stage,
            }
            scheduled.append(item)
            seen.add(record["id"])

    leftovers = [record for record in records if record["id"] not in seen]
    leftovers.sort(key=_curriculum_key)
    for order, record in enumerate(leftovers):
        item = dict(record)
        item["curriculum"] = {
            "stage": "overflow",
            "stage_index": len(stages),
            "order_in_stage": order,
        }
        scheduled.append(item)

    write_jsonl(output_path, scheduled)
    return scheduled


def _curriculum_key(record: dict[str, Any]) -> tuple[int, int, int, str]:
    tool_count = len(record.get("tools", []))
    return (
        int(record.get("difficulty", 1)),
        int(record.get("context_tokens", 0)),
        tool_count,
        str(record.get("id", "")),
    )

