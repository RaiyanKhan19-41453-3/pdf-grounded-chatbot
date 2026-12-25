"""Unit tests for the engineered core: expressions, trees, tables, storage, cache, app."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import decision_tree, expressions, storage, tables
from app.cache import AnswerCache
from app.chunking import Chunk
from app.main import create_app
from app.vectorstore import Store


# ---- safe expression evaluator ------------------------------------------------

@pytest.mark.parametrize("expr,variables,expected", [
    ("intercept + area_w * area + age_w * age",
     {"intercept": 40, "area_w": 2.1, "area": 70, "age_w": -1.5, "age": 5}, 179.5),
    ("1 / (1 + exp(-z))", {"z": 0}, 0.5),
    ("old - rate * grad", {"old": 2, "rate": 0.1, "grad": 3}, 1.7),
    ("(sens * prior) / (sens * prior + fpr * (1 - prior))",
     {"sens": 0.95, "prior": 0.01, "fpr": 0.05}, 0.95 * 0.01 / (0.95 * 0.01 + 0.05 * 0.99)),
])
def test_safe_evaluator(expr, variables, expected):
    assert expressions.evaluate(expr, variables) == pytest.approx(expected)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo pwned')",
    "open('/etc/passwd').read()",
    "2 ** 100000",
    "1 / 0",
    "x.__class__",
])
def test_safe_evaluator_rejects_dangerous_expressions(expr):
    with pytest.raises((ValueError, SyntaxError, ZeroDivisionError, OverflowError)):
        expressions.evaluate(expr, {"x": 2})


# ---- generic decision-tree parsing -------------------------------------------

TREE_LINES = [
    "                                           Income above 40k?",
    "                                          no                   yes",
    "                            Has guarantor?                 Debt ratio above 0.45?",
    "                            yes          no                   yes           no",
    "                      Approve             Reject          Reject           Approve",
]


@pytest.mark.parametrize("question,leaf", [
    ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "Reject"),
    ("Loan tree: income above 40k, debt ratio 0.3. Approve?", "Approve"),
    ("Loan tree: income below 40k, no guarantor. Approve?", "Reject"),
    ("Loan tree: income below 40k, has guarantor. Approve?", "Approve"),
    ("Loan tree: income 50k, debt ratio 0.2. Approve?", "Approve"),
])
def test_decision_tree_traces_all_paths(question, leaf):
    root = decision_tree.parse_tree(TREE_LINES)
    result = decision_tree.evaluate(root, question)
    assert result is not None and result[0] == leaf and len(result[1]) == 2


def test_decision_tree_refuses_unknown_scenario():
    assert decision_tree.evaluate(decision_tree.parse_tree(TREE_LINES),
                                  "What is a random forest?") is None


# ---- generic table parsing ----------------------------------------------------

def test_table_parser_joins_wrapped_header_and_cells():
    lines = [
        "    Algorithm               Interpret-    Needs          Scales to     Best suited for",
        "                            ability       scaling        big data",
        "    k-nearest neigh-        medium        yes            slow          small, low-dimensional",
        "    bours                                                              data",
        "    Naïve Bayes             medium        no             yes           text classification",
    ]
    parsed = tables.parse_table(lines)
    assert parsed.header[0] == "Algorithm"
    assert parsed.header[1] == "Interpretability"
    assert parsed.header[3] == "Scales to big data"
    assert parsed.rows[0][0] == "k-nearest neighbours"
    assert len(parsed.rows) == 2


def test_table_value_filter_and_yes_no():
    lines = [
        "                                  Ordinary least squares         Ridge                 Lasso",
        " Direct formula available                   yes                   yes                   no",
        " Sets weights exactly to zero               no                    no                    yes",
    ]
    hit = {"label": "Table 3.5.1", "page": 18, "caption": "compared",
           "text": "\n".join(lines), "raw_lines": lines,
           "section": "3.5 Regularisation", "type": "table"}
    yes = tables.answer_from_table("Does ridge have a direct formula available?", hit)
    no = tables.answer_from_table("Does ridge set weights exactly to zero?", hit)
    assert yes["answer"].startswith("Yes.") and 'for "Ridge"' in yes["answer"]
    assert no["answer"].startswith("No.") and "lasso" in no["answer"].lower()


# ---- safe, versioned index storage --------------------------------------------

def test_storage_round_trip_without_pickle(tmp_path: Path):
    chunks = [Chunk(id="p5-text-000-000", text="Machine learning learns from data.",
                    search_text="text PDF page 5\nMachine learning learns from data.",
                    type="text", section="1 What Is Machine Learning?", page=5,
                    label="", caption="", raw_lines=[])]
    store = Store.build(chunks, "hash", directory=tmp_path)
    assert not list(tmp_path.glob("*.pkl"))
    loaded = Store.load("hash", directory=tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in chunks]
    assert loaded.meta is not None and loaded.meta.schema_version == storage.SCHEMA_VERSION
    assert loaded.search("machine learning from data", 1)[0]["id"] == chunks[0].id


def test_rrf_fusion_is_usable():
    store = Store.load("hash", fusion="rrf")
    hits = store.search("Which algorithms are slow to scale to big data?", 5)
    assert hits and any(h["label"] == "Table A.1.1" for h in hits)


# ---- cache and app factory -----------------------------------------------------

def test_cache_lru_ttl_and_stats():
    cache = AnswerCache(maxsize=2, ttl_seconds=60)
    assert cache.get("What is ML?") is None
    cache.put("What is ML?", {"answer": "x", "sources": []})
    assert cache.get("  what is ml? ") == {"answer": "x", "sources": []}
    cache.put("a", {}); cache.put("b", {}); cache.put("c", {})
    assert cache.stats()["entries"] == 2
    short = AnswerCache(maxsize=2, ttl_seconds=-1)
    short.put("q", {})
    assert short.get("q") is None


def test_cache_respects_expiry():
    cache = AnswerCache(maxsize=2, ttl_seconds=1)
    cache.put("q", {"answer": "x", "sources": []})
    cache._entries["q"] = (time.monotonic() - 1, {"answer": "x", "sources": []})
    assert cache.get("q") is None


def test_app_factory_is_isolated_and_contract_valid(monkeypatch):
    monkeypatch.setattr(Store, "load", classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(
        ValueError("no index"))))
    monkeypatch.setattr(Store, "build", classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(
        ValueError("no PDF"))))
    app = create_app(store=None)
    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        assert client.get("/health/ready").json() == {"status": "degraded"}
        assert client.post("/ask", json={"question": "hi"}).status_code == 503
        assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
    assert app.state.cache.stats()["entries"] == 0


def test_real_app_probes_metrics_and_headers():
    from app.main import app
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["index_schema"] == storage.SCHEMA_VERSION
        assert client.get("/health/ready").json() == {"status": "ok"}
        resp = client.post("/ask", json={"question": "What is k-fold cross-validation?"})
        assert resp.status_code == 200
        assert "X-Request-ID" in resp.headers and "X-Response-Time-Ms" in resp.headers
        assert client.get("/metrics").json()["cache"]["hits"] >= 0
