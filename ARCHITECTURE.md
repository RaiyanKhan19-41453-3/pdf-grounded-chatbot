# Architecture

```
                          INDEX TIME  (docker compose --profile tools run --rm ingest)
    data/Machine_Learning_Essentials.pdf
               |
               | pdftotext -layout, per PDF page 5..48
               v
    +-------------------------------------------+
    | app/extraction.py: typed blocks           |
    | text | table | figure | formula |         |
    | definition | worked_example | key_idea    |
    | each tagged: section, PDF page, label     |
    +-------------------------------------------+
               |  (atomic: never split a table / figure / formula)
               v
    app/chunking.py  ->  ~850-char prose chunks + whole structured blocks
               |
               +----> index/chunks.json              (human-readable)
               +----> index/figure_descriptions.json (no vision model needed)
               +----> index/formulas.json
               |
               | app/embeddings.py: 4096-d hash of word/bigram/char n-grams
               v
    app/vectorstore.py -> FAISS IndexFlatIP + BM25 -> index/faiss.index,
               |                                      vectors.npy, bm25.json, meta.json
               v
    app/storage.py: schema version + PDF SHA-256 validation (no pickle)


                          QUERY TIME  (POST /ask)
    {"question": "..."}
               |
               v
    app/main.py (create_app, lifespan, app factory; Pydantic validation -> 422)
               |
               v
    app/service.py (QAService) --> cache.py (bounded TTL LRU, hit -> return)
               |
               v
    app/vectorstore.search()  weighted dense+BM25 (or RRF) -> top 6 chunks
               |
               v
    confidence gate (BM25 + dense + IDF-weighted coverage)
               | too low ----------------------> {"answer": "I don't know...", "sources": []}
               v
    app/calculator.py + expressions.py  (declarative specs, safe AST, context-verified)
               |  yes -> Python arithmetic + working + sources
               |  no
               v
    app/llm.py  [if LLM_PROVIDER is set]
               |  Gemini / OpenAI-compatible / local Ollama; context = chunks only
               |  failure -> fall through
               v
    deterministic extractive fallback (app/answers.py)
               |-- table   -> app/tables.py (row/column parsing, value filters, yes/no)
               |-- figure  -> app/decision_tree.py (x-position tree parse + trace)
               |-- text    -> sentence selection / definition extraction
               v
    app/sources.py maps internal types -> {text, table, figure, formula}
               v
    {"answer": "...", "sources": [{section, page, type, label}, ...]}
```

## Design invariants

- **Layout text before anything else.** The hardest cases are tables, figures
  and numbers; a plain text dump destroys the first two. `extraction.py` is the
  only module that touches the PDF.
- **Atomic chunks.** Chunking by raw character count would cut a table between
  its header and its rows. Labels encode section numbers, so a figure on the
  next page still gets the right citation.
- **No untrusted deserialization.** The index contains only JSON and numeric
  arrays, with a schema version and PDF digest in `meta.json`. A stale or
  corrupted index is rebuilt, never blindly trusted.
- **One source of truth.** Every answer path receives the same retrieved chunks.
  The LLM prompt, extractive fallback, calculator specs and decision tree all
  refuse to use outside knowledge; arithmetic is computed by a whitelisted AST
  evaluator, never by `eval` or by the LLM.
- **Isolation and observability.** `create_app(store, cache)` allows independent
  instances in tests; middleware emits `X-Request-ID`, `X-Response-Time-Ms` and
  structured JSON logs; `/health/live`, `/health/ready` and `/metrics` expose
  state without altering the `/ask` response schema.
