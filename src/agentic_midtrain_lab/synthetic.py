from __future__ import annotations

from typing import Any

from .io_utils import read_jsonl, write_jsonl
from .llm import make_teacher


def generate_trajectories(
    seed_path: str,
    output_path: str,
    generation_config: dict[str, Any],
) -> list[dict[str, Any]]:
    seeds = read_jsonl(seed_path)
    teacher = make_teacher(generation_config)
    samples_per_seed = int(generation_config.get("samples_per_seed", 1))
    trajectories: list[dict[str, Any]] = []
    for seed in seeds:
        for variant in range(samples_per_seed):
            trajectories.append(teacher.create_trajectory(seed, variant))
    write_jsonl(output_path, trajectories)
    return trajectories

