"""Thread-safe bounded LRU cache with TTL for repeated questions."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict


class AnswerCache:
    def __init__(self, maxsize: int = 128, ttl_seconds: int = 300):
        self.maxsize = max(0, maxsize)
        self.ttl = max(0, ttl_seconds)
        self._entries: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(question: str) -> str:
        return " ".join(question.lower().split())

    def get(self, question: str) -> dict | None:
        if self.maxsize == 0 or self.ttl == 0:
            return None
        with self._lock:
            entry = self._entries.get(self.key(question))
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if expires_at < time.monotonic():
                del self._entries[self.key(question)]
                self.misses += 1
                return None
            self._entries.move_to_end(self.key(question))
            self.hits += 1
            return value

    def put(self, question: str, value: dict) -> None:
        if self.maxsize == 0 or self.ttl == 0:
            return
        with self._lock:
            key = self.key(question)
            self._entries[key] = (time.monotonic() + self.ttl, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict:
        with self._lock:
            return {"entries": len(self._entries), "hits": self.hits, "misses": self.misses}
