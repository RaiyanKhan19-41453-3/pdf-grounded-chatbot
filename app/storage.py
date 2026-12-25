"""Versioned, pickle-free index persistence.

Only numeric arrays (`.npy`, FAISS) and JSON are read from disk. Metadata
records the schema version, embedder, PDF digest and build time so a stale or
mismatched index is rejected instead of silently producing wrong citations.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class IndexMeta:
    schema_version: int
    embedder: str
    chunk_count: int
    dimension: int
    pdf_sha256: str
    built_at: str

    @classmethod
    def create(cls, embedder: str, chunk_count: int, dimension: int,
               pdf_sha256: str) -> "IndexMeta":
        return cls(schema_version=SCHEMA_VERSION, embedder=embedder,
                   chunk_count=chunk_count, dimension=dimension,
                   pdf_sha256=pdf_sha256,
                   built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @classmethod
    def read(cls, directory: Path) -> "IndexMeta":
        data = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        meta = cls(**data)
        if meta.schema_version != SCHEMA_VERSION:
            raise ValueError(f"index schema {meta.schema_version} != {SCHEMA_VERSION}")
        return meta

    def write(self, directory: Path) -> None:
        (directory / "meta.json").write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_chunks(directory: Path, chunks: list[Chunk]) -> None:
    (directory / "chunks.json").write_text(
        json.dumps([c.as_dict() for c in chunks], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


def read_chunks(directory: Path) -> list[Chunk]:
    data = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
    return [Chunk.from_dict(d) for d in data]


def write_bm25(directory: Path, bm25: BM25Okapi, corpus_tokens: list[list[str]]) -> None:
    (directory / "bm25.json").write_text(
        json.dumps({"k1": bm25.k1, "b": bm25.b, "corpus_tokens": corpus_tokens},
                   ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8")


def read_bm25(directory: Path) -> BM25Okapi:
    data = json.loads((directory / "bm25.json").read_text(encoding="utf-8"))
    return BM25Okapi(data["corpus_tokens"], k1=data["k1"], b=data["b"])


def write_vectors(directory: Path, vectors: np.ndarray, index) -> None:
    np.save(directory / "vectors.npy", vectors)
    import faiss
    faiss.write_index(index, str(directory / "faiss.index"))


def read_vectors(directory: Path):
    import faiss
    return np.load(directory / "vectors.npy"), faiss.read_index(str(directory / "faiss.index"))
