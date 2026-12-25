# Test report

Run everything in Docker with one command:

```bash
docker compose --profile tools run --rm tests
```

Provider during the reported run: **`none`** (no API key — deterministic no-key
answerer). 27 questions, all sent through `POST /ask` in the FastAPI app.

## Results

| Suite | Result |
|---|---|
| QA questions (`tests.run_tests`) | **27/27** |
| Schema / error checks | **6/6** |
| Extraction golden checks (`tests.test_extraction`) | **13/13** |
| Retrieval recall@10 (`tests.test_retrieval`) | **10/10** |
| Unit tests (`pytest tests/unit`) | **39 passed** |

| QA category | Correct | Total |
|---|---:|---:|
| Text (definitions / explanations) | 5 | 5 |
| Tables | 6 | 6 |
| Figures | 5 | 5 |
| Calculations | 6 | 6 |
| Not in the book ("I don't know") | 5 | 5 |
| **Total** | **27** | **27** |

A question counts as correct only if the answer contains the expected facts
**and** `sources` contains the expected page (and label where stated). Full
question-by-question output is in `index/test_results.json`.

Six extra checks verify exact response keys, valid `sources` schema (`type` in
`text/table/figure/formula`, `page` 1–48, table/figure-only labels),
empty-question rejection (422), LLM-failure fallback, missing-index 503, and
unreadable-PDF graceful degradation.

Representative cases:

- "Which algorithms are slow to scale to big data?" → k-nearest neighbours and
  kernel SVM, `Table A.1.1`, p. 47.
- "Loan tree: income above 40k, debt ratio 0.5. Approve?" → **Reject**, traced
  through `Figure 7.1.1`, p. 33.
- "House-price model: 70 m², 5 years old. Price?" → 179.5 thousand dollars
  ($179,500), worked example p. 16.
- "Does ridge regression set weights to exactly zero?" → **No**; only lasso
  does, `Table 3.5.1`, p. 18.
- "Does k-nearest neighbours scale well to big data?" → **No**, `Table A.1.1`, p. 47.
- "What is the capital of France?" → `"I don't know..."`, `sources: []`.

## Bugs found while testing and fixed

1. **Table and figure questions returned HTTP 500** — `raw_lines` was dropped
   during serialization. Fixed by carrying it through `Chunk.as_dict()`.
2. **Out-of-book questions were answered from the book** — stopwords made BM25
   match every chunk. Fixed with content-word indexing and, later, IDF-weighted
   query-term coverage as an abstention signal.
3. **Wrapped header scored as a data row** — "Interpret-" / "ability" in Table
   A.1.1 was treated as a row. Fixed by detecting wrapped headers and
   rejoining wrapped cells; the header now reads `Interpretability`.
4. **Wrong yes/no column** — the shortcut took the first `yes` cell instead of
   the one in the requested column. Fixed by matching both subject row and
   header column before reading the value.
5. **Comparison-table columns shifted** — tables with a blank first header
   column were one cell wider than the header. Fixed by left-padding the header.
6. **Unsupported source types** — internal categories leaked into `sources`.
   Fixed with a single mapping in `app/sources.py`.
7. **Sigmoid numerator deleted** — the page cleaner removed a bare `1` above
   the formula. Fixed by only removing a footer equal to the printed page number.
8. **Calculation responses had an extra key** — the schema check initially
   inspected only text answers. Fixed to validate all 27 responses.
9. **RRF tuning** — evaluating reciprocal rank fusion showed it weakened
   precision on short factoid questions; it is kept as an optional fusion mode
   while `weighted` remains the tested default.

## Verification of the published state

CI (`.github/workflows/ci.yml`) builds the image, runs all four suites and
smoke-tests `/health`, `/health/ready`, `/metrics` and `/ask` on every push/PR.
A fresh clone built with `docker compose up --build -d` was also checked with
the full suite and live API calls, producing identical results.

## Still weak

- The no-key answerer is extractive and uses some heuristic routing (e.g. wider
  lookup for comparison tables). With `LLM_PROVIDER` set, fluency improves but
  depends on the external model following the grounding prompt; re-run the suite
  whenever the provider changes.
- Figures whose meaning lives only in shapes (e.g. exact ROC curves) are
  searchable only via caption; no vision model is used at runtime.
- Metrics are in-process counters; no distributed telemetry backend.
