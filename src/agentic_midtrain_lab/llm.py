from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class TeacherModel(Protocol):
    def create_trajectory(self, seed_task: dict[str, Any], variant: int) -> dict[str, Any]:
        """Return a synthetic agent trajectory for a seed task."""


@dataclass
class MockTeacher:
    """Deterministic teacher used for local demos and tests."""

    def create_trajectory(self, seed_task: dict[str, Any], variant: int) -> dict[str, Any]:
        tools = list(seed_task.get("tools", []))
        plan = [
            f"Clarify the target answer for {seed_task['domain']}.",
            "Select the minimum tool sequence needed to verify facts.",
            "Execute tools, inspect outputs, then produce a grounded answer.",
        ]
        tool_calls = [
            {
                "tool": tool,
                "arguments": self._arguments_for(tool, seed_task),
                "rationale": f"Use {tool} because the task declares it as required evidence.",
            }
            for tool in tools
        ]
        reflection = (
            "Check whether every requested deliverable is answered, whether the final answer "
            "is grounded in tool evidence, and whether tool arguments are valid."
        )
        return {
            "id": f"syn_{seed_task['id']}_{variant:03d}",
            "source_id": seed_task["id"],
            "domain": seed_task["domain"],
            "difficulty": int(seed_task.get("difficulty", 1)),
            "context": seed_task.get("context", ""),
            "instruction": seed_task.get("instruction", ""),
            "expected_answer": seed_task.get("expected_answer", ""),
            "tools": tools,
            "context_tokens": estimate_tokens(seed_task.get("context", "")),
            "trajectory": {
                "plan": plan,
                "tool_calls": tool_calls,
                "reflection": reflection,
                "final_answer": self._final_answer(seed_task, variant),
            },
            "metadata": {
                "teacher": "mock",
                "variant": variant,
                "synthetic_type": "planning_tool_use",
            },
        }

    def _arguments_for(self, tool: str, seed_task: dict[str, Any]) -> dict[str, Any]:
        if tool == "sql":
            return {
                "query": (
                    "SELECT region, SUM(amount) AS completed_revenue "
                    "FROM orders WHERE status = 'completed' GROUP BY region;"
                )
            }
        if tool == "python":
            return {"code": "compute mean, max index, standard deviation, and z-scores"}
        if tool == "file_search":
            return {"query": seed_task.get("instruction", "")[:120]}
        return {"input": seed_task.get("instruction", "")}

    def _final_answer(self, seed_task: dict[str, Any], variant: int) -> str:
        return (
            f"Answer variant {variant}: {seed_task.get('expected_answer', '')} "
            "The response should cite tool evidence and explicitly close the user request."
        )


@dataclass
class OpenAICompatibleTeacher:
    """Minimal OpenAI-compatible chat client using the standard library."""

    api_key: str
    base_url: str
    model: str
    temperature: float = 0.4

    def create_trajectory(self, seed_task: dict[str, Any], variant: int) -> dict[str, Any]:
        prompt = (
            "Create one high-quality agentic SFT trajectory as strict JSON. "
            "Fields: plan (array of strings), tool_calls (array with tool, arguments, rationale), "
            "reflection (string), final_answer (string). Do not include markdown.\n\n"
            f"Seed task:\n{json.dumps(seed_task, ensure_ascii=False)}\n"
            f"Variant: {variant}"
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {
                    "role": "system",
                    "content": "You generate valid, grounded agent training trajectories.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Teacher API request failed: {exc}") from exc

        response_data = json.loads(raw)
        content = response_data["choices"][0]["message"]["content"]
        trajectory = json.loads(content)
        return {
            "id": f"syn_{seed_task['id']}_{variant:03d}",
            "source_id": seed_task["id"],
            "domain": seed_task["domain"],
            "difficulty": int(seed_task.get("difficulty", 1)),
            "context": seed_task.get("context", ""),
            "instruction": seed_task.get("instruction", ""),
            "expected_answer": seed_task.get("expected_answer", ""),
            "tools": list(seed_task.get("tools", [])),
            "context_tokens": estimate_tokens(seed_task.get("context", "")),
            "trajectory": trajectory,
            "metadata": {
                "teacher": self.model,
                "variant": variant,
                "synthetic_type": "planning_tool_use",
            },
        }


def make_teacher(config: dict[str, Any]) -> TeacherModel:
    provider = os.getenv("AGENTIC_LAB_PROVIDER") or config.get("teacher_provider", "mock")
    if provider == "mock":
        return MockTeacher()
    if provider == "openai_compatible":
        api_key = os.environ["AGENTIC_LAB_API_KEY"]
        base_url = os.getenv("AGENTIC_LAB_BASE_URL", "https://api.openai.com/v1")
        model = os.getenv("AGENTIC_LAB_MODEL", "gpt-4.1-mini")
        return OpenAICompatibleTeacher(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=float(config.get("temperature", 0.4)),
        )
    raise ValueError(f"Unknown teacher provider: {provider}")


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))

