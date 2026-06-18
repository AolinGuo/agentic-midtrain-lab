from __future__ import annotations

import ast
import operator
import sqlite3
from dataclasses import dataclass
from typing import Any


class ToolError(RuntimeError):
    pass


@dataclass
class ToolResult:
    tool: str
    output: str
    ok: bool = True


class ToolExecutor:
    def __init__(self) -> None:
        self._documents: dict[str, str] = {}

    def add_document(self, name: str, text: str) -> None:
        self._documents[name] = text

    def execute(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        if tool == "python":
            return ToolResult(tool=tool, output=str(safe_math_eval(arguments.get("expression", "0"))))
        if tool == "sql":
            return ToolResult(tool=tool, output=run_demo_sql(arguments.get("query", "")))
        if tool == "file_search":
            return ToolResult(tool=tool, output=self.search(arguments.get("query", "")))
        return ToolResult(tool=tool, output=f"Unsupported tool: {tool}", ok=False)

    def search(self, query: str) -> str:
        query_tokens = {token.lower() for token in query.split()}
        scored: list[tuple[int, str, str]] = []
        for name, text in self._documents.items():
            score = sum(1 for token in query_tokens if token in text.lower())
            scored.append((score, name, text))
        scored.sort(reverse=True)
        if not scored or scored[0][0] == 0:
            return "No relevant document found."
        _, name, text = scored[0]
        return f"{name}: {text[:500]}"


def run_demo_sql(query: str) -> str:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE orders(order_id INT, customer_id INT, region TEXT, amount REAL, status TEXT)")
    connection.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
        [
            (1, 101, "north", 120.0, "completed"),
            (2, 102, "south", 80.0, "pending"),
            (3, 103, "north", 30.0, "completed"),
            (4, 104, "west", 200.0, "completed"),
        ],
    )
    try:
        rows = connection.execute(query).fetchall()
    except sqlite3.Error as exc:
        raise ToolError(str(exc)) from exc
    finally:
        connection.close()
    return repr(rows)


def safe_math_eval(expression: str) -> float:
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](visit(node.operand))
        raise ToolError("Only numeric arithmetic expressions are allowed.")

    return visit(ast.parse(expression, mode="eval"))

