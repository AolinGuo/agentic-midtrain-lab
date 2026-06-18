from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agentic_midtrain_lab.curriculum import build_curriculum
from agentic_midtrain_lab.io_utils import read_jsonl, write_jsonl
from agentic_midtrain_lab.memory import MemoryChunk, select_context
from agentic_midtrain_lab.quality import filter_trajectories
from agentic_midtrain_lab.synthetic import generate_trajectories


class PipelineTest(unittest.TestCase):
    def test_generate_filter_and_curriculum(self) -> None:
        with TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            seed_path = tmp_path / "seed.jsonl"
            synthetic_path = tmp_path / "synthetic.jsonl"
            filtered_path = tmp_path / "filtered.jsonl"
            train_path = tmp_path / "train.jsonl"
            write_jsonl(
                seed_path,
                [
                    {
                        "id": "seed_1",
                        "domain": "data_analysis",
                        "difficulty": 2,
                        "tools": ["sql"],
                        "context": "orders table with revenue",
                        "instruction": "Compute completed revenue by region",
                        "expected_answer": "group by region",
                    }
                ],
            )

            generated = generate_trajectories(
                str(seed_path),
                str(synthetic_path),
                {"samples_per_seed": 1, "teacher_provider": "mock"},
            )
            self.assertEqual(len(generated), 1)
            first_record = read_jsonl(synthetic_path)[0]
            self.assertEqual(first_record["trajectory"]["tool_calls"][0]["tool"], "sql")

            filtered = filter_trajectories(
                str(synthetic_path),
                str(filtered_path),
                {"min_score": 0.5, "max_near_duplicate_jaccard": 0.95},
            )
            self.assertEqual(len(filtered), 1)
            self.assertGreaterEqual(filtered[0]["quality"]["overall"], 0.5)

            scheduled = build_curriculum(
                str(filtered_path),
                str(train_path),
                {"stages": [{"name": "warmup", "max_difficulty": 2, "max_context_tokens": 1000}]},
            )
            self.assertEqual(scheduled[0]["curriculum"]["stage"], "warmup")

    def test_memory_retrieval_finds_relevant_chunk(self) -> None:
        chunks = [
            MemoryChunk(id="a", text="Travel policy requires receipts.", importance=0.2),
            MemoryChunk(
                id="b",
                text="Vendor Onboarding requires security review before purchase approval.",
                importance=0.8,
            ),
        ]
        selected = select_context(
            chunks,
            query="vendor security review",
            budget_tokens=80,
            strategy="retrieval",
        )
        self.assertEqual(selected[0].id, "b")


if __name__ == "__main__":
    unittest.main()
