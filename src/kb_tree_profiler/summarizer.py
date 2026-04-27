from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class SummarizerBackend(Protocol):
    def summarize(self, texts: list[str], max_words: int) -> str: ...


@dataclass(slots=True)
class ExtractiveSummarizer:
    model: str = "extractive"

    def summarize(self, texts: list[str], max_words: int) -> str:
        return _extractive_summary(texts, max_words)

def _extractive_summary(texts: list[str], max_words: int) -> str:
    content = " ".join(texts).strip()
    if not content:
        return ""
    words = content.split()
    return " ".join(words[:max_words])
