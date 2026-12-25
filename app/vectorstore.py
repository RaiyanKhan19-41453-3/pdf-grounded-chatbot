"""FAISS vector index + BM25 hybrid retrieval.

Two fusion strategies are supported:
- `weighted` (default): dense cosine + saturating BM25, tuned for short
  factoid questions where exact terms (table labels, algorithm names) matter.
- `rrf`: reciprocal rank fusion, useful when keyword scores have very
  different scales across queries.

`confidence()` also reports IDF-weighted query-term coverage over the top
results, which is a more general abstention signal than a single score.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from . import config, storage
from .chunking import Chunk
from .embeddings import get_embedder

WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of in to for on with by as from and or is are was were be been
being this that these those it its you your we our i he she they them their there here
what which who whom whose how when where why does do did done can could will would should
about according book into over under above below than then so not no yes""".split())
RRF_K = 60
DENSE_WEIGHT = 0.62
KEYWORD_WEIGHT = 0.38


def stem(word: str) -> str:
    """Light suffix normalisation: regularisation/regularizer -> regular."""
    for suffix in ("isations", "izations", "isation", "ization", "isers", "izers",
                   "iser", "izer", "ations", "ation"):
        if word.endswith(suffix) and len(word) > len(suffix) + 3:
            return word[:-len(suffix)]
    if len(word) > 5 and word.endswith("ing") and not word.endswith(("sing", "ring")):
        return word[:-3]
    if len(word) > 4 and word.endswith("es") and not word.endswith(("ses", "xes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Content words only, lightly stemmed."""
    return [stem(t) for t in WORD.findall(text.lower()) if t not in STOPWORDS]


def subject_of(question: str) -> list[str]:
    m = re.search(r"\b(?:what is|define|definition of)\s+(?:an?|the)?\s*([a-z0-9 \-]+)",
                  question.lower())
    if not m:
        return []
    return tokenize(re.split(r"\s+(?:according|in|for|of the book|used)\b", m.group(1))[0])


class Store:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, bm25: BM25Okapi,
                 embedder_name: str, fusion: str = "weighted"):
        self.chunks = chunks
        self.embedder = get_embedder(embedder_name)
        self.vectors = vectors
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors))
        self.bm25 = bm25
        self.corpus_tokens = [tokenize(c.search_text) for c in chunks]
        self.fusion = fusion if fusion in {"weighted", "rrf"} else "weighted"
        self._doc_freq: Counter = Counter()
        for tokens in self.corpus_tokens:
            self._doc_freq.update(set(tokens))
        self.meta: storage.IndexMeta | None = None

    @classmethod
    def build(cls, chunks: list[Chunk], kind: str = "hash",
              directory: Path | None = None, fusion: str = "weighted") -> "Store":
        embedder = get_embedder(kind)
        vectors = embedder.embed([c.search_text for c in chunks])
        corpus_tokens = [tokenize(c.search_text) for c in chunks]
        bm25 = BM25Okapi(corpus_tokens)
        store = cls(chunks, vectors, bm25, embedder.name, fusion)
        store.corpus_tokens = corpus_tokens
        digest = storage.sha256_file(config.PDF_PATH) if config.PDF_PATH.exists() else ""
        store.meta = storage.IndexMeta.create(embedder.name, len(chunks),
                                              vectors.shape[1], digest)
        store.save(directory or config.INDEX_DIR)
        return store

    @classmethod
    def load(cls, kind: str = "hash", directory: Path | None = None,
             fusion: str = "weighted") -> "Store":
        directory = directory or config.INDEX_DIR
        meta = storage.IndexMeta.read(directory)
        expected = storage.sha256_file(config.PDF_PATH) if config.PDF_PATH.exists() else ""
        if meta.pdf_sha256 and expected and meta.pdf_sha256 != expected:
            raise ValueError("index was built from a different PDF; run the ingest profile")
        chunks = storage.read_chunks(directory)
        bm25 = storage.read_bm25(directory)
        vectors, index = storage.read_vectors(directory)
        if len(chunks) != meta.chunk_count or vectors.shape != (meta.chunk_count, meta.dimension):
            raise ValueError("index files are inconsistent with meta.json")
        store = cls(chunks, vectors, bm25, meta.embedder, fusion)
        store.index = index
        store.meta = meta
        return store

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        storage.write_chunks(directory, self.chunks)
        storage.write_bm25(directory, self.bm25, self.corpus_tokens)
        storage.write_vectors(directory, self.vectors, self.index)
        if self.meta:
            self.meta.write(directory)

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._doc_freq.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def coverage(self, question: str, hits: list[dict]) -> float:
        """IDF-weighted fraction of query terms found anywhere in the top hits."""
        terms = set(tokenize(question))
        if not terms:
            return 0.0
        found = set()
        for hit in hits[:6]:
            found.update(tokenize(hit["text"]))
            found.update(tokenize(hit.get("caption", "")))
        covered = sum(self._idf(t) for t in terms & found)
        total = sum(self._idf(t) for t in terms)
        return covered / total if total else 0.0

    def search(self, question: str, k: int | None = None) -> list[dict]:
        k = k or config.TOP_K
        pool = min(max(k * 3, 12), len(self.chunks))
        if pool == 0:
            return []
        query = self.embedder.embed([question])[0]
        dense, dense_ids = self.index.search(np.ascontiguousarray(query[None, :]), pool)
        keyword = np.asarray(self.bm25.get_scores(tokenize(question)), dtype=np.float32)
        kw_norm = keyword / np.maximum(keyword + 12.0, 1e-9)
        kw_order = np.argsort(-keyword)[:pool]

        subject_tokens = subject_of(question)
        results = []
        seen = set()
        if self.fusion == "rrf":
            fused: dict[int, float] = {}
            for rank, idx in enumerate(dense_ids[0]):
                idx = int(idx)
                if idx >= 0:
                    fused[idx] = fused.get(idx, 0.0) + DENSE_WEIGHT / (RRF_K + rank + 1)
            for rank, idx in enumerate(kw_order):
                idx = int(idx)
                if keyword[idx] > 0:
                    fused[idx] = fused.get(idx, 0.0) + KEYWORD_WEIGHT / (RRF_K + rank + 1)
            dense_by_idx = {int(idx): float(dense[0, rank])
                            for rank, idx in enumerate(dense_ids[0]) if int(idx) >= 0}
            for idx, score in fused.items():
                results.append((idx, score, dense_by_idx.get(idx, 0.0)))
        else:
            for rank, idx in enumerate(dense_ids[0]):
                idx = int(idx)
                if idx < 0 or idx in seen:
                    continue
                seen.add(idx)
                score = DENSE_WEIGHT * float(dense[0, rank]) + KEYWORD_WEIGHT * float(kw_norm[idx])
                results.append((idx, score, float(dense[0, rank])))

        scored = []
        for idx, score, dense_score in results:
            lead = self.chunks[idx].text[:160].lower()
            if subject_tokens and all(t in lead for t in subject_tokens):
                score += min(0.18, 0.12 * len(subject_tokens))
            scored.append({
                **self.chunks[idx].as_dict(),
                "score": round(score, 5),
                "dense": round(dense_score, 4),
                "bm25": round(float(keyword[idx]), 4),
            })
        scored.sort(key=lambda r: (r["score"], r["dense"]), reverse=True)
        return scored[:k]

    def best(self, question: str, k: int | None = None) -> tuple[list[dict], dict]:
        hits = self.search(question, k)
        if not hits:
            return [], {"dense": 0.0, "bm25": 0.0, "score": 0.0, "coverage": 0.0}
        return hits, {
            "dense": hits[0]["dense"],
            "bm25": hits[0]["bm25"],
            "score": hits[0]["score"],
            "coverage": round(self.coverage(question, hits), 4),
        }
