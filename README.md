# PDF Grounded Chatbot

A retrieval-grounded question-answering API for **`Machine_Learning_Essentials.pdf`**.
The bot may only use that book. Everything runs in Docker — nothing is installed
on the host.

## Run it

```bash
# Build the image (the index is built during the image build)
docker compose up --build -d

# Test it
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which algorithms are slow to scale to big data?"}'
```

Expected response shape:

```json
{
  "answer": "...",
  "sources": [{"section": "A.1 Algorithm Selection Guide", "page": 47,
               "type": "table", "label": "Table A.1.1"}]
}
```

If the book has no answer: `{"answer": "I don't know. This is not covered in the book.", "sources": []}`.

`sources[].type` is always one of `text`, `table`, `figure`, `formula` and
`sources[].label` is a table/figure number or an empty string. Internal labels
such as "definition" and "worked example" are search categories only; they are
mapped to `text` before the response is sent. `page` is the **PDF** page (1–48).
The contract is enforced by Pydantic models (`app/schemas.py`) and FastAPI's
`response_model`, so `/openapi.json` documents it exactly.

Every response carries `X-Request-ID` and `X-Response-Time-Ms`; structured JSON
log lines include the same fields. `GET /metrics` exposes request count, 5xx
count, average latency and uptime.

Stop with `docker compose down`. Rebuild the index with
`docker compose --profile tools run --rm ingest`.

## Configuration

Copy `.env.example` to `.env` and export the variables (compose reads them from
the shell environment). The tool works with **no** key:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `none` | `none`, `gemini` or `openai` (also covers local Ollama) |
| `GEMINI_API_KEY` | – | Free key from Google AI Studio |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model |
| `LLM_BASE_URL` | `http://ollama:11434/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `qwen2.5:3b` | Model served by that endpoint |
| `EMBEDDINGS` | `hash` | `hash` (offline) or `sentence-transformers` |
| `RETRIEVAL_TOP_K` | `6` | Chunks sent to the answerer |

Fully local LLM, no API key:

```bash
docker compose --profile llm up -d --build        # starts Ollama
docker exec -it <ollama-container> ollama pull qwen2.5:3b
LLM_PROVIDER=openai docker compose up -d --build api
```

## How it works (main choices)

**Extraction.** `pdftotext -layout` (poppler, installed in the image) is run per
page. Layout mode matters: it keeps the 15 tables' columns aligned and keeps the
text drawn *inside* the 18 figures (the decision tree's questions and leaves are
real text in the PDF, not pixels). Each page becomes typed blocks — `text`,
`table`, `figure`, `formula`, `definition`, `worked_example`, `key_idea` — with
section, PDF page and table/figure label. Figure captions plus their embedded
text are stored as searchable descriptions in `index/figure_descriptions.json`,
so the tool needs **no vision model at runtime**. All four numbered formulas are
also listed with page and section in `index/formulas.json`.

**Chunking.** Tables, figures, formulas and worked examples are single atomic
chunks: a table row without its header, or a tree without its root, is useless.
Only ordinary prose is split, at sentence boundaries, into ≈850-character
pieces. This is small enough for precise retrieval and large enough to keep a
definition and its explanation together.

**Search.** Chunks are embedded with a deterministic 4096-dimensional hash of
word/bigram/character n-grams (no download, no key) and stored in **FAISS**
(inner product over L2-normalised vectors = cosine). BM25 keyword scores are
mixed in (0.62 dense / 0.38 keyword) so exact terms such as "lasso" and
"Table A.1.1" still win. Yes/no comparison questions also do a wider table
lookup, so a comparison table that is not in the first six hits can still be
used. `sentence-transformers` can be selected instead.

**Answering.** Retrieved chunks are the only context. With a key, a strict
prompt tells the LLM to answer only from that context, correct false premises,
and show arithmetic; sources are taken from the labels/pages it cites. Without
a key, a deterministic answerer selects the matching table rows, figure text or
sentences and cites them directly. Calculations run in Python (`calculator.py`)
using constants and formulas verified to be in the retrieved chunks — the LLM
never does the arithmetic. Questions below the confidence threshold return
"I don't know" with an empty sources list.

## Tests

```bash
docker compose --profile tools run --rm tests
```

One command runs three suites:
- `tests.run_tests` — 27 questions (5 text, 6 tables, 5 figures, 6 calculations,
  5 out-of-book) plus six schema/error checks (empty input, LLM failure
  fallback, missing index, unreadable PDF). Results: `index/test_results.json`.
- `tests.test_extraction` — 13 golden checks on the 15 tables, 18 figures,
  4 formulas and atomic chunking.
- `tests.test_retrieval` — recall@10 on 10 paraphrased questions (10/10).
- `pytest tests/unit` — 16 unit tests for stemming, schemas, chunking, source
  mapping and the calculator.

`.github/workflows/ci.yml` runs the same build and suites on every push/PR.
See `TEST_REPORT.md` for detailed results.

## Files

- `app/extraction.py` — PDF → typed blocks
- `app/chunking.py` — atomic chunks
- `app/embeddings.py`, `app/vectorstore.py` — embeddings, FAISS + BM25
- `app/llm.py`, `app/calculator.py`, `app/answers.py` — grounded answering
- `app/main.py` — FastAPI `POST /ask`, `/health`
- `app/ingest.py` — index build
- `index/*.json` — committed extraction artifacts (human-readable)
- `requirements.lock.txt` — exact versions used to build the image
- `app/schemas.py`, `app/metrics.py` — API contract and observability

## Known limitations

- Figure descriptions are built from text drawn in the PDF plus the caption,
  not from a vision model. Plots whose meaning is only in the shapes (e.g. the
  exact curve of Figure 7.1.2) are represented by their caption only.
- Wrapped table cells (e.g. "Linear / logistic re-" + "gression") remain as two
  physical lines in the raw text, which can make the rendered row look odd.
- The no-key answerer is accurate but less fluent than an LLM, and still uses
  some hand-tuned table/figure routing. The LLM path is available via
  `LLM_PROVIDER` but is not the default because reviewers may call the API
  without a key. Chat history, streaming and a web UI are not implemented
  (optional bonus only).
