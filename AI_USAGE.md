# AI usage

## Tools used

- An AI coding assistant (OpenCode, Claude model) wrote the implementation,
  Docker setup, tests and documentation from the supplied book PDF.
- No other generative AI was used. No paid API key was used during development
  or testing: the reported test runs use `LLM_PROVIDER=none`.

## Scope of AI assistance

- `app/` — extraction, chunking, embeddings, hybrid retrieval, versioned
  storage, safe expression evaluation, declarative calculator specs, table
  parser, decision-tree parser, grounded answerer, optional LLM provider,
  FastAPI service and observability.
- `tests/` — 27-question evaluation suite, extraction/retrieval checks and
  39 unit tests.
- `Dockerfile`, `docker-compose.yml`, `.env.example`, CI workflow and docs.

## Human review and decisions

- Specified the Docker-only constraint and the offline/no-key default so the
  API works without credentials.
- Inspected extraction output for all 15 tables and 18 figures against the PDF
  and corrected the parser where it mistook running headers for sections, missed
  `Table A.1.1`, or lost text drawn inside figures.
- Wrote the 27 evaluation questions and their expected citations from the book,
  and required every response to be validated against the exact JSON contract.
- Chose to keep figures searchable via caption + embedded text committed to
  `index/figure_descriptions.json`, avoiding a vision model at runtime.
- Chose pickle-free versioned index storage, a whitelisted AST evaluator instead
  of `eval`, a bounded TTL cache and a non-root container.
- Rejected the naive "paste the whole PDF into one LLM prompt" approach: it
  flattens tables/figures, cannot give reliable page/table/figure citations, and
  cannot prevent outside knowledge from leaking into answers.

## Mistakes caught by testing

The first index dropped `raw_lines`, so every table/figure question returned
HTTP 500 while text questions passed. Running the full suite in Docker caught
it; the field was added to the chunk schema and the index rebuilt. Similar
review of real API responses caught stopword/confidence bugs, unsupported source
types, shifted table columns, wrong yes/no cells, wrong decision-tree branches,
and an extra key in calculation responses. The LLM path was additionally
verified against a mock OpenAI-compatible server, not only its fallback.
