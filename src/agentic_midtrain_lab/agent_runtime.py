from __future__ import annotations

from typing import Any

from .tools import ToolExecutor


def replay_trajectory(record: dict[str, Any], executor: ToolExecutor | None = None) -> dict[str, Any]:
    executor = executor or ToolExecutor()
    results: list[dict[str, Any]] = []
    for call in record.get("trajectory", {}).get("tool_calls", []):
        tool = call.get("tool")
        arguments = call.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {"input": str(arguments)}
        try:
            result = executor.execute(tool, arguments)
            results.append({"tool": tool, "ok": result.ok, "output": result.output})
        except Exception as exc:  # noqa: BLE001 - evaluation records tool failures.
            results.append({"tool": tool, "ok": False, "output": str(exc)})
    success = bool(results) and all(result["ok"] for result in results)
    return {
        "record_id": record.get("id"),
        "tool_calls": len(results),
        "tool_success": success,
        "results": results,
    }

