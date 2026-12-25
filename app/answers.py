"""Grounded answering: retrieval -> confidence gate -> calculator -> LLM -> extraction."""
from __future__ import annotations

import re

from . import calculator, decision_tree, llm as llm_module, tables
from .sources import public_source
from .vectorstore import Store, tokenize

UNKNOWN = "I don't know. This is not covered in the book."
source_of = public_source
MIN_COVERAGE = 0.25


def unknown() -> dict:
    return {"answer": UNKNOWN, "sources": []}


def score_sentence(sentence: str, qtokens: set[str]) -> float:
    tokens = set(tokenize(sentence))
    overlap = qtokens & tokens
    # A sentence that opens with the thing being asked about is usually the
    # definition ("Machine learning is ...", "A parameter is ...").
    lead = 3.0 if any(sentence.lower().lstrip().startswith(t) for t in qtokens) else 0.0
    return 2.0 * len(overlap) + lead


def dedupe_sources(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for item in items:
        key = (item["section"], item["page"], item["label"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def answer_from_text(question: str, hits: list[dict]) -> dict:
    qtokens = set(tokenize(question))
    if re.search(r"\bdifference\b|\bversus\b|\bvs\b", question.lower()):
        comparison = re.search(r"difference between\s+(.+?)\s+and\s+(.+?)(?:\?|$)",
                               question.lower())
        picked: list[dict] = []
        if comparison:
            for term in comparison.groups():
                term_tokens = set(tokenize(term))
                ranked = sorted(
                    (h for h in hits[:5] if term_tokens & set(tokenize(h["text"]))),
                    key=lambda h: (bool(term_tokens & set(tokenize(h["text"][:130]))), h["bm25"]),
                    reverse=True,
                )
                if ranked and ranked[0] not in picked:
                    picked.append(ranked[0])
        if len(picked) == 2:
            return {"answer": "According to the book: " + " ".join(h["text"] for h in picked),
                    "sources": dedupe_sources([source_of(h) for h in picked])}
    first = hits[0]["text"].lstrip()
    if (hits[0]["type"] == "text" and len(first) > 40
            and any(first.lower().startswith(t) for t in qtokens)):
        return {"answer": "According to the book: " + first[:1100],
                "sources": [source_of(hits[0])]}
    structured = [h for h in hits[:3]
                  if h["type"] in {"definition", "worked_example", "key_idea"}
                  and len(h["text"]) < 1400]
    if structured:
        return {"answer": "According to the book: " + " ".join(h["text"] for h in structured[:2]),
                "sources": dedupe_sources([source_of(h) for h in structured[:2]])}
    sentences: list[tuple[float, str, dict]] = []
    for hit in hits[:3]:
        for sentence in re.split(r"(?<=[.!?])\s+", hit["text"].replace("\n", " ")):
            sentence = sentence.strip()
            if len(sentence) > 20:
                sentences.append((score_sentence(sentence, qtokens), sentence, hit))
    sentences.sort(key=lambda x: x[0], reverse=True)
    if not sentences or sentences[0][0] == 0:
        return {"answer": f"According to the book: {hits[0]['text'][:700]}",
                "sources": [source_of(hits[0])]}
    chosen = sentences[:1]
    for candidate in sentences[1:]:
        if candidate[1] not in chosen[0][1] and candidate[0] > 0:
            chosen.append(candidate)
        if len(chosen) == 3:
            break
    answer = "According to the book: " + " ".join(s[1] for s in chosen)
    return {"answer": answer, "sources": dedupe_sources([source_of(s[2]) for s in chosen])}


def table_row_relevant(question: str, hit: dict) -> bool:
    """True when a table has a row whose label names the question's subject."""
    qtokens = set(tokenize(question))
    for raw in hit.get("raw_lines", [])[2:]:
        cells = re.split(r"\s{2,}", raw.strip())
        if cells and qtokens & set(tokenize(cells[0])):
            return True
    return False


def answer_from_figure(question: str, hit: dict) -> dict:
    tree = decision_tree.answer_from_figure(question, hit.get("raw_lines", []),
                                            hit["label"], hit["page"])
    if tree:
        return {"answer": tree["answer"], "sources": [source_of(hit)]}
    body = "\n".join(hit["raw_lines"]).strip()
    detail = f" The figure itself shows: {body[:500]}." if body else ""
    return {"answer": (f"{hit['caption']} ({hit['label']}, p. {hit['page']}).{detail}"),
            "sources": [source_of(hit)]}


def answer(question: str, store: Store) -> dict:
    hits, confidence = store.best(question)
    # Multiple independent abstention signals: literal keyword overlap,
    # dense similarity and IDF-weighted query-term coverage.
    if not hits or confidence["bm25"] < 2.0 or confidence["coverage"] < MIN_COVERAGE \
            or (confidence["dense"] < 0.14 and confidence["bm25"] < 4.0):
        return unknown()

    calculated = calculator.try_calculate(question, hits)
    if calculated:
        return calculated

    try:
        generated = llm_module.generate(question, hits)
    except Exception:  # any LLM failure falls back to grounded extraction
        generated = None
    if generated:
        if generated.startswith("I don't know") and confidence["bm25"] < 6.0:
            return unknown()
        return {"answer": generated, "sources": llm_module.select_sources(generated, hits)}

    top = hits[0]
    # Yes/no comparison questions are usually answered most precisely by a
    # comparison table in the context.
    if re.match(r"^(does|do|is|are|can|will)\b", question.strip().lower()):
        qtokens = set(tokenize(question))
        table_hit = next((h for h in hits if h["type"] == "table"
                          and table_row_relevant(question, h)), None)
        comparison = qtokens & {"scale", "scal", "scaling", "big", "data",
                                "accuracy", "interpretability", "speed",
                                "fast", "slow", "cost", "effort", "needs"}
        if table_hit is None and comparison:
            wider, _ = store.best(question, 16)
            table_hit = next((h for h in wider if h["type"] == "table"
                              and table_row_relevant(question, h)), None)
        if table_hit:
            top = table_hit
    if re.search(r"\bfigure\b|\bshown in\b", question.lower()):
        figure_hit = next((h for h in hits[:4] if h["type"] == "figure"), None)
        if figure_hit:
            top = figure_hit
    if top["type"] == "table":
        return tables.answer_from_table(question, top)
    if top["type"] == "figure":
        return answer_from_figure(question, top)
    return answer_from_text(question, hits)
