"""Application service: orchestrates retrieval, caching and grounded answering."""
from __future__ import annotations

from .answers import answer
from .cache import AnswerCache
from .vectorstore import Store


class QAService:
    def __init__(self, store: Store | None, cache: AnswerCache | None = None):
        self.store = store
        self.cache = cache or AnswerCache()

    @property
    def ready(self) -> bool:
        return self.store is not None

    def ask(self, question: str) -> dict:
        cached = self.cache.get(question)
        if cached is not None:
            return cached
        if self.store is None:
            raise RuntimeError("PDF or index unavailable; please try again later")
        result = answer(question, self.store)
        self.cache.put(question, result)
        return result
