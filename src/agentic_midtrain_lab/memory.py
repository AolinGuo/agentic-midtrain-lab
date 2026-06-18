from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .llm import estimate_tokens


@dataclass(frozen=True)
class MemoryChunk:
    id: str
    text: str
    importance: float = 0.5

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


def select_context(
    chunks: Iterable[MemoryChunk],
    query: str,
    budget_tokens: int,
    strategy: str,
) -> list[MemoryChunk]:
    chunk_list = list(chunks)
    if strategy == "full":
        return _take_until_budget(chunk_list, budget_tokens)
    if strategy == "sliding":
        return _take_until_budget(list(reversed(chunk_list)), budget_tokens)
    if strategy == "summary":
        summary = summarize_chunks(chunk_list)
        return _take_until_budget([summary], budget_tokens)
    if strategy == "retrieval":
        ranked = sorted(
            chunk_list,
            key=lambda chunk: lexical_overlap(query, chunk.text),
            reverse=True,
        )
        return _take_until_budget(ranked, budget_tokens)
    if strategy == "hybrid":
        summary = summarize_chunks(chunk_list)
        ranked = sorted(
            chunk_list,
            key=lambda chunk: lexical_overlap(query, chunk.text) + chunk.importance,
            reverse=True,
        )
        return _take_until_budget([summary] + ranked, budget_tokens)
    raise ValueError(f"Unknown memory strategy: {strategy}")


def summarize_chunks(chunks: list[MemoryChunk]) -> MemoryChunk:
    if not chunks:
        return MemoryChunk(id="summary", text="", importance=0)
    top = sorted(chunks, key=lambda chunk: chunk.importance, reverse=True)[:3]
    text = "Summary: " + " ".join(chunk.text.split(".")[0] for chunk in top)
    return MemoryChunk(id="summary", text=text, importance=1.0)


def lexical_overlap(query: str, text: str) -> float:
    query_tokens = {token.lower() for token in query.split()}
    text_tokens = {token.lower().strip(".,;:!?") for token in text.split()}
    if not query_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _take_until_budget(chunks: list[MemoryChunk], budget_tokens: int) -> list[MemoryChunk]:
    selected: list[MemoryChunk] = []
    used = 0
    for chunk in chunks:
        if used + chunk.tokens > budget_tokens and selected:
            continue
        if chunk.tokens > budget_tokens and not selected:
            selected.append(
                MemoryChunk(
                    id=chunk.id,
                    text=" ".join(chunk.text.split()[: max(1, budget_tokens)]),
                    importance=chunk.importance,
                )
            )
            break
        selected.append(chunk)
        used += chunk.tokens
    return selected

