from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .io_utils import read_jsonl, write_jsonl

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def score_record(record: dict[str, Any]) -> dict[str, float]:
    trajectory = record.get("trajectory", {})
    plan = trajectory.get("plan", [])
    tool_calls = trajectory.get("tool_calls", [])
    final_answer = trajectory.get("final_answer", "")
    declared_tools = set(record.get("tools", []))
    used_tools = {call.get("tool") for call in tool_calls if isinstance(call, dict)}

    structural = sum(
        [
            bool(record.get("instruction")),
            bool(record.get("context")),
            isinstance(plan, list) and len(plan) >= 2,
            isinstance(tool_calls, list),
            bool(final_answer),
        ]
    ) / 5
    tool_alignment = 1.0 if used_tools.issubset(declared_tools) else 0.0
    tool_coverage = 1.0 if declared_tools.issubset(used_tools) else 0.5 if used_tools else 0.0
    answer_grounding = min(1.0, len(str(final_answer).split()) / 18)
    difficulty_balance = min(1.0, max(1, int(record.get("difficulty", 1))) / 5)

    overall = (
        structural * 0.35
        + tool_alignment * 0.2
        + tool_coverage * 0.2
        + answer_grounding * 0.15
        + difficulty_balance * 0.1
    )
    return {
        "overall": round(overall, 4),
        "structural": round(structural, 4),
        "tool_alignment": round(tool_alignment, 4),
        "tool_coverage": round(tool_coverage, 4),
        "answer_grounding": round(answer_grounding, 4),
        "difficulty_balance": round(difficulty_balance, 4),
    }


def filter_trajectories(
    input_path: str,
    output_path: str,
    quality_config: dict[str, Any],
) -> list[dict[str, Any]]:
    records = read_jsonl(input_path)
    min_score = float(quality_config.get("min_score", 0.7))
    max_jaccard = float(quality_config.get("max_near_duplicate_jaccard", 0.9))
    accepted: list[dict[str, Any]] = []
    fingerprints: list[set[str]] = []

    for record in records:
        scores = score_record(record)
        record["quality"] = scores
        if scores["overall"] < min_score:
            continue
        fingerprint = text_fingerprint(record)
        if any(jaccard(fingerprint, prior) > max_jaccard for prior in fingerprints):
            continue
        fingerprints.append(fingerprint)
        accepted.append(record)

    write_jsonl(output_path, accepted)
    return accepted


def text_fingerprint(record: dict[str, Any]) -> set[str]:
    trajectory = record.get("trajectory", {})
    text = " ".join(
        [
            str(record.get("instruction", "")),
            str(record.get("context", "")),
            " ".join(map(str, trajectory.get("plan", []))),
            str(trajectory.get("final_answer", "")),
        ]
    )
    tokens = [token.lower() for token in TOKEN_RE.findall(text)]
    counts = Counter(tokens)
    return {token for token, count in counts.items() if count >= 1}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / max(1, len(left | right))

