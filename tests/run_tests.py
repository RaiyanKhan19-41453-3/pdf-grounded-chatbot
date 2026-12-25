"""Run the 27 question suite against the in-process FastAPI app."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import config
from app import answers as answers_module
from app import vectorstore as vectorstore_module
from app.main import app, create_app

QUESTIONS = Path(__file__).with_name("test_questions.json")


def source_ok(expected: list[dict], actual: list[dict]) -> bool:
    for e in expected:
        if not any(s["page"] == e["page"] and (not e["label"] or s["label"] == e["label"])
                   for s in actual):
            return False
    return True


ALLOWED_TYPES = {"text", "table", "figure", "formula"}
SOURCE_KEYS = {"section", "page", "type", "label"}


def schema_violation(body: dict) -> str | None:
    if set(body) != {"answer", "sources"}:
        return f"response keys: {sorted(body)}"
    for source in body["sources"]:
        if not (set(source) == SOURCE_KEYS
                and source["type"] in ALLOWED_TYPES
                and isinstance(source["page"], int) and 1 <= source["page"] <= 48
                and (source["label"] == ""
                     or source["label"].startswith(("Table ", "Figure ")))):
            return f"source: {source}"
    return None


def extra_checks(client: TestClient, violations: list[str]) -> dict:
    """Schema, empty input, LLM failure and unreadable-file behaviour."""
    results: dict[str, bool] = {}
    results["response_keys_exact"] = not violations
    results["source_schema_valid"] = not violations
    results["empty_question_rejected"] = client.post(
        "/ask", json={"question": "   "}).status_code == 422

    with patch.object(answers_module.llm_module, "generate", side_effect=RuntimeError("LLM down")):
        results["llm_error_falls_back"] = client.post(
            "/ask", json={"question": "What is k-fold cross-validation?"}).status_code == 200

    saved = app.state.service.store
    app.state.service.store = None
    results["missing_index_returns_503"] = client.post(
        "/ask", json={"question": "What is machine learning?"}).status_code == 503
    app.state.service.store = saved

    with patch.object(vectorstore_module.Store, "load", side_effect=Exception("no index")), \
         patch.object(vectorstore_module.Store, "build", side_effect=Exception("no PDF")):
        degraded = create_app()
        with TestClient(degraded) as broken:
            results["unreadable_pdf_degrades"] = (
                not degraded.state.service.ready
                and broken.get("/health").json()["status"] == "degraded"
            )

    print("\nSCHEMA / ERROR CHECKS")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    for problem in violations:
        print(f"  VIOLATION  {problem}")
    return results


def main() -> None:
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    per_cat = defaultdict(lambda: [0, 0])
    failures = []
    violations: list[str] = []
    with TestClient(app) as client:
        expected_provider = client.get("/health").json()["provider"]
        for case in cases:
            response = client.post("/ask", json={"question": case["question"]})
            if response.status_code != 200:
                failures.append({**case, "error": response.text[:200], "got": ""})
                per_cat[case["category"]][1] += 1
                continue
            got = response.json()
            problem = schema_violation(got)
            if problem:
                violations.append(f"{case['question']}: {problem}")
            answer = got.get("answer", "")
            # Book text is hard-wrapped; collapse whitespace before matching.
            low = " ".join(answer.lower().split())
            keywords = [" ".join(k.lower().split()) for k in case["keywords"]]
            if case.get("match") == "any":
                keyword_ok = any(k in low for k in keywords)
            else:
                keyword_ok = all(k in low for k in keywords)
            ok = keyword_ok and source_ok(case["sources"], got.get("sources", []))
            per_cat[case["category"]][0] += int(ok)
            per_cat[case["category"]][1] += 1
            if not ok:
                failures.append({**case, "got": answer, "got_sources": got.get("sources", [])})

    print(f"LLM provider during test: {expected_provider}")
    extra = extra_checks(client, violations)
    total_ok = sum(v[0] for v in per_cat.values())
    print(f"TOTAL: {total_ok}/{len(cases)}")
    for category, (ok, total) in per_cat.items():
        print(f"  {category:14s} {ok}/{total}")
    print("\nFAILURES")
    for f in failures:
        print(f" - [{f['category']}] {f['question']}")
        print(f"   expected: {f['keywords']} @ {f['sources']}")
        print(f"   got: {f.get('got', '')[:280]} | {f.get('got_sources', f.get('error', ''))}")

    out = config.INDEX_DIR / "test_results.json"
    out.write_text(json.dumps({"provider": expected_provider,
                               "per_category": dict(per_cat),
                               "total": f"{total_ok}/{len(cases)}",
                               "schema_and_errors": extra,
                               "failures": failures}, indent=2, ensure_ascii=False))
    print(f"\nSaved detail to {out}")


if __name__ == "__main__":
    main()
