from __future__ import annotations

import argparse
from pathlib import Path

from .curriculum import build_curriculum
from .evaluation import run_evaluation
from .io_utils import read_json, resolve_path
from .quality import filter_trajectories
from .reporting import build_report
from .synthetic import generate_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic mid-training simulation lab")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ["generate", "filter", "sample", "eval", "report", "run-all"]:
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", default="configs/pipeline.json")
    args = parser.parse_args()
    run_command(args.command, Path(args.config))


def run_command(command: str, config_path: Path) -> None:
    config = read_json(config_path)
    paths = config["paths"]

    seed_tasks = resolve_path(config_path, paths["seed_tasks"])
    docs = resolve_path(config_path, paths["long_context_docs"])
    synthetic = resolve_path(config_path, paths["synthetic"])
    filtered = resolve_path(config_path, paths["filtered"])
    train = resolve_path(config_path, paths["train"])
    eval_path = resolve_path(config_path, paths["eval"])
    report = resolve_path(config_path, paths["report"])

    if command in {"generate", "run-all"}:
        records = generate_trajectories(str(seed_tasks), str(synthetic), config.get("generation", {}))
        print(f"generated={len(records)} path={synthetic}")
    if command in {"filter", "run-all"}:
        records = filter_trajectories(str(synthetic), str(filtered), config.get("quality", {}))
        print(f"filtered={len(records)} path={filtered}")
    if command in {"sample", "run-all"}:
        records = build_curriculum(str(filtered), str(train), config.get("curriculum", {}))
        print(f"sampled={len(records)} path={train}")
    if command in {"eval", "run-all"}:
        summary = run_evaluation(str(train), str(docs), str(eval_path), config.get("evaluation", {}))
        print(f"eval_records={summary['num_records']} path={eval_path}")
    if command in {"report", "run-all"}:
        build_report(str(train), str(eval_path), str(report))
        print(f"report={report}")

