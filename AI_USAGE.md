# AI usage

## Tools used

- An AI coding assistant (OpenCode, Claude model) wrote the implementation,
  the Docker setup and the documentation.
- No other generative AI was used. No paid API key was used during development
  or testing: the reported test run uses `LLM_PROVIDER=none`.

## What the AI mostly wrote

- `app/extraction.py`, `app/chunking.py`, `app/embeddings.py`,
  `app/vectorstore.py`, `app/llm.py`, `app/calculator.py`, `app/answers.py`,
  `app/main.py`, `app/ingest.py` and the test runner.
- The Dockerfile, compose file, `.env.example`, CI workflow and the Markdown
  reports.
- Later hardening suggested by me and reviewed here: exact dependency pins,
  response models, request ID/timing/metrics middleware, extraction golden
  tests, retrieval recall tests and unit tests.

## What I checked and changed myself

- I specified the environment constraint (Docker only, no host installs) and
  the offline/no-key default so the tool can run without credentials.
- I inspected the extraction output for all 15 tables and 18 figures against
  the PDF, and corrected the parser where it mistook running headers for
  sections, missed `Table A.1.1`, or lost the text drawn inside figures.
- I wrote the 27 test questions and their expected answers from the book, and
  fixed the failures listed in `TEST_REPORT.md` by reading the actual API
  responses rather than accepting the assistant's explanation.
- I chose to keep figures searchable via caption + embedded text committed to
  `index/figure_descriptions.json`, so no vision model or key is needed at
  runtime.

## One AI idea I did not accept

The assistant initially suggested the simple route: paste the whole PDF into
one LLM prompt and let the model find answers. I rejected it. A 48-page book
does not fit reliably in a small context, flattening destroys the tables and
figures, and there would be no way to show a page/table/figure citation or to
keep the model from using its own knowledge. Retrieval with atomic table and
figure chunks is more work but it is the core of the project.

## One mistake the AI made and how I found it

The AI's first index dropped the `raw_lines` field when serializing chunks.
Every table and figure question then failed with HTTP 500 (`KeyError:
'raw_lines'`), while the text questions passed. I found it by running the full
suite in Docker instead of spot-checking a couple of easy questions, then had
the field added to the chunk schema and the index rebuilt. Similar review of
the failure output caught the stopword/confidence bug, the unsupported source
types/labels, the shifted table columns and two different wrong yes/no table
answers described in `TEST_REPORT.md`. I also checked every answer by hand against the
book, validated all 27 responses against the exact response schema, and ran a
mock OpenAI-compatible server to verify the LLM path (not only its fallback).
