# PDF Grounded Chatbot

A retrieval-grounded question-answering API for **`Machine_Learning_Essentials.pdf`**.
The assistant may only use that book: out-of-scope questions return
`"I don't know"` with an empty sources list. Everything runs in Docker —
nothing is installed on the host.

## API contract

`POST /ask`

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which algorithms are slow to scale to big data?"}'
```

```json
{
  "answer": "...",
  "sources": [{"section": "A.1 Algorithm Selection Guide", "page": 47,
               "type": "table", "label": "Table A.1.1"}]
}
```

- `answer` — string; `"I don't know. This is not covered in the book."` when the
  book has no answer.
- `sources` — array of `{section, page, type, label}`:
  - `type` is one of `text`, `table`, `figure`, `formula`. Internal categories
    (`definition`, `worked_example`, `key_idea`) are mapped to `text`.
  - `page` is the **PDF** page (1–48).
  - `label` is a table/figure number (e.g. `Table A.1.1`) or `""`.
- The contract is enforced by Pydantic models in `app/schemas.py` via FastAPI's
  `response_model`; `/openapi.json` documents it exactly. Empty or oversized
  questions return `422`; an unavailable index returns `503`.

Every response carries `X-Request-ID` and `X-Response-Time-Ms`; logs are
structured JSON with the same fields. Additional endpoints: `GET /health`,
`GET /health/live`, `GET /health/ready`, `GET /metrics`.

## Run it

```bash
docker compose up --build -d
docker compose down
```

The index is built during the image build and stored in `index/`. To rebuild it
from the PDF: `docker compose --profile tools run --rm ingest`. The API mounts
`index/` read-only; if your host UID/GID differs from `1000:1000`, export
`HOST_UID=$(id -u) HOST_GID=$(id -g)` when running `ingest`. The `tests` service
uses the image's own writable index, so it works under any host UID.

## Configuration

Copy `.env.example` to `.env` and export variables (compose reads them from the
shell environment). The service works with **no API key**.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `none` | `none`, `gemini` or `openai` (also covers local Ollama) |
| `GEMINI_API_KEY` | – | Google AI Studio key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model |
| `LLM_BASE_URL` | `http://ollama:11434/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `qwen2.5:3b` | Model served by that endpoint |
| `EMBEDDINGS` | `hash` | `hash` (offline) or `sentence-transformers` |
| `RETRIEVAL_TOP_K` | `6` | Chunks sent to the answerer |
| `RETRIEVAL_FUSION` | `weighted` | `weighted` (dense + BM25) or `rrf` |
| `CACHE_SIZE` | `128` | Bounded LRU answer cache entries (0 disables) |
| `CACHE_TTL_SECONDS` | `300` | Cache TTL (0 disables) |

Fully local LLM, no API key:

```bash
docker compose --profile llm up -d --build
docker exec -it <ollama-container> ollama pull qwen2.5:3b
LLM_PROVIDER=openai docker compose up -d --build api
```

## How it works

**Extraction (`app/extraction.py`).** `pdftotext -layout` (poppler in the image)
is run per PDF page. Layout mode keeps the 15 tables' columns aligned and keeps
text drawn *inside* the 18 figures (the decision tree's questions and leaves are
real text, not pixels). Pages become typed blocks — `text`, `table`, `figure`,
`formula`, `definition`, `worked_example`, `key_idea` — each tagged with section,
PDF page and table/figure label. No vision model at runtime.

**Chunking (`app/chunking.py`).** Tables, figures, formulas, worked examples,
definitions and key ideas are atomic chunks: a table row without its header or a
tree without its root is useless. Only ordinary prose is split, at sentence
boundaries, into ≈850-character pieces.

**Index (`app/storage.py`, `app/embeddings.py`, `app/vectorstore.py`).**
Deterministic 4096-d feature hashing of word/bigram/character n-grams +
BM25 over FAISS inner product. Weighted dense/keyword fusion is the default;
reciprocal rank fusion (`RETRIEVAL_FUSION=rrf`) is available. Persistence is
pickle-free: `chunks.json`, `bm25.json`, `vectors.npy`, `faiss.index` and
`meta.json` (schema version, embedder, chunk count, PDF SHA-256, build time).
A stale or mismatched index is rejected and rebuilt rather than silently cited.
`sentence-transformers` can be selected via `EMBEDDINGS`.

**Confidence gating.** Abstention uses BM25 overlap, dense similarity and
IDF-weighted query-term coverage over the top results, so questions using
entirely out-of-book vocabulary return `"I don't know"` with `[]`.

**Grounded answering.**
- `app/calculator.py` + `app/expressions.py`: declarative formula specs require
  the formula/constants to be present in retrieved chunks, extract numeric
  inputs, and evaluate a whitelisted Python AST (no `eval`). The LLM never does
  arithmetic. Bayes' posterior, sigmoid, gradient descent, confusion-matrix
  measures and the book's worked linear model are computed from parsed values.
- `app/tables.py`: reconstructs headers/rows from aligned layout, rejoins
  wrapped cells, and selects rows/columns generically for comparisons,
  yes/no property questions and value filters.
- `app/decision_tree.py`: parses binary trees drawn in figure text by x-position
  and traces conditions generically for scenario questions.
- `app/llm.py`: optional strict grounding prompt for Gemini / OpenAI-compatible
  / local Ollama; any failure falls back to the deterministic extractive
  answerer (`app/answers.py`), which is the no-key default.

**Service (`app/main.py`, `app/service.py`, `app/cache.py`).** `create_app()` is
an app factory with a lifespan context, injected `QAService`, bounded TTL LRU
cache, request-ID/timing middleware, body-size guard, and `/health/live`,
`/health/ready`, `/metrics` probes. The container runs as a non-root user.

## Tests

```bash
docker compose --profile tools run --rm tests
```

One command runs four suites:

- `tests.run_tests` — 27 questions (5 text, 6 tables, 5 figures, 6 calculations,
  5 out-of-book) plus six schema/error checks. Results: `index/test_results.json`.
- `tests.test_extraction` — 13 golden checks on the 15 tables, 18 figures,
  4 formulas and atomic chunking.
- `tests.test_retrieval` — recall@10 on 10 paraphrased questions (10/10).
- `pytest tests/unit` — 39 unit tests covering stemming, schemas, chunking,
  source mapping, safe expression evaluation, decision trees, table parsing,
  storage round-trips, RRF, cache, and app-factory isolation.

`.github/workflows/ci.yml` runs the same build, suites and a live API smoke
test on every push/PR. See `TEST_REPORT.md` for results and `ARCHITECTURE.md`
for the data flow.

## Files

| Path | Purpose |
|---|---|
| `Dockerfile`, `docker-compose.yml` | Reproducible non-root image and profiles (`tools`, `llm`) |
| `requirements.txt`, `requirements.lock.txt` | Documented ranges / exact pinned versions |
| `app/extraction.py`, `app/chunking.py` | PDF → typed atomic blocks → chunks |
| `app/embeddings.py`, `app/vectorstore.py`, `app/storage.py` | Embeddings, hybrid retrieval, versioned index |
| `app/tables.py`, `app/decision_tree.py`, `app/calculator.py`, `app/expressions.py` | Structured reasoning |
| `app/llm.py`, `app/answers.py`, `app/sources.py` | Grounded answer generation and citation mapping |
| `app/main.py`, `app/service.py`, `app/cache.py`, `app/schemas.py`, `app/metrics.py` | FastAPI service, contract, cache, observability |
| `app/ingest.py` | Index and committed artifact build |
| `index/` | Committed human-readable artifacts plus index binaries |
| `tests/` | Evaluation, extraction/retrieval checks and unit tests |

## Known limitations

- Figure descriptions use text drawn in the PDF plus the caption, not a vision
  model. Plots whose meaning lives only in shapes (e.g. the exact ROC curve)
  are represented by their caption only.
- Wrapped table cells are rejoined, but a few long cells still render as two
  fragments in the raw layout text.
- The no-key answerer is deterministic and extractive rather than conversational,
  and still uses some heuristic routing (comparison table lookup). The LLM path
  is opt-in via `LLM_PROVIDER` because the default must work without a key.
- Metrics are in-process counters, not a distributed telemetry backend.
