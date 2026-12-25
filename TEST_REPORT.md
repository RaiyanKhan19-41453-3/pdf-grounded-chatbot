# Test report

Run with `docker compose --profile tools run --rm tests`.
Provider during the reported run: **`none`** (no API key — the deterministic
no-key answerer). 27 questions, all run through `POST /ask` in the real app.

## Results

| Category | Correct | Total |
|---|---:|---:|
| Text (definitions / explanations) | 5 | 5 |
| Tables | 6 | 6 |
| Figures | 5 | 5 |
| Calculations | 6 | 6 |
| Not in the book ("I don't know") | 5 | 5 |
| **Total** | **27** | **27** |

`docker compose --profile tools run --rm tests` now also runs
`tests.test_extraction` (13 golden checks, all passing),
`tests.test_retrieval` (10 paraphrased questions, recall@10 = 10/10) and
`pytest tests/unit` (16 unit tests, all passing). The same command runs in
GitHub Actions on every push/PR (`.github/workflows/ci.yml`). I also
exported a fresh clone from the committed git state, ran
`docker compose up --build -d`, and ran all suites there: identical results.
Six extra checks also passed: exact response keys, valid `sources` schema
(`type` in `text/table/figure/formula`, `page` 1–48, table/figure-only labels),
empty-question rejection (422), LLM-failure fallback, missing-index 503, and
unreadable-PDF graceful degradation.

A question counts as correct only if the answer contains the expected facts
**and** the `sources` list contains the expected page (and label where stated).
Full question-by-question output is in `index/test_results.json`.

Representative questions from the evaluation set:

- "Which algorithms are slow to scale to big data?" → k-nearest neighbours and
  kernel SVM, `Table A.1.1`, p. 47.
- "Loan tree: income above 40k, debt ratio 0.5. Approve?" → **Reject** by
  following the yes/yes path in `Figure 7.1.1`, p. 33.
- "House-price model: 70 m², 5 years old. Price?" → 179.5 thousand dollars
  ($179,500), worked example p. 16.
- "Does ridge regression set weights to exactly zero?" → **No**; only lasso
  does, `Table 3.5.1`, p. 18.
- "Does k-nearest neighbours scale well to big data?" → **No**, it is slow,
  `Table A.1.1`, p. 47 (a false-premise question added after testing).

## Mistakes the tool made (found while testing, then fixed)

1. **Table and figure questions returned HTTP 500.** The index serialized
   chunks without the `raw_lines` field, but the table/figure answerers read
   that field. It only showed up when I ran the suite, because text questions
   never touch it. Fixed by carrying `raw_lines` through `Chunk.as_dict()` and
   rebuilding the index.

2. **"What is the capital of France?" was answered from the book.** Stopwords
   were indexed, so BM25 matched "the", "is" and "of" in almost every chunk
   and the confidence threshold never fired. Fixed by indexing content words
   only and requiring either real keyword overlap or a low dense score before
   answering. The five out-of-book questions now return an empty sources list.

3. **"Which algorithms are slow to scale to big data?" returned
   `ability | scaling | big data`.** Table A.1.1 has a wrapped header
   ("Interpret-" / "ability") and wrapped cells; the header fragment was being
   scored as a data row. Fixed by detecting wrapped headers, rejoining wrapped
   cells to their row, and selecting whole rows by the value in the "Scales to
   big data" column.

4. **"Does ridge regression set weights to exactly zero?" answered "Yes".**
   The yes/no shortcut took the first `yes` cell it saw, which belonged to a
   different row ("Direct formula available"). Fixed by first choosing the row
   whose wording matches the question, then choosing the column whose header
   matches the subject ("Ridge"). It now answers "No" and shows the lasso cell.

5. **The loan-tree question followed the wrong branch.** The regex looked for
   lowercase "income above" in the figure text, where it is capitalised, and
   crashed. After lowercasing, "income above 40k" was compared numerically as
   `40 > 40 = false`, so the tool reported the guarantor branch. Fixed by
   treating "above 40k" as an assertion of that branch, then checking the debt
   threshold; it now reports `income -> yes; debt 0.5 > 0.45 -> yes; Reject`.

6. **Sources used unsupported types and labels.** The API allows only
   `text/table/figure/formula`, but text answers returned `type: "definition"`
   and `label: "Definition 1.1.1"`. I found this by validating every response
   against the brief, not by the keyword tests. Fixed with a single mapping
   (`app/sources.py`) so definition/worked-example/key-idea chunks are reported
   as `text` with an empty label.

7. **Comparison-table columns were shifted by one.** In Table 3.5.1 and
   Table 6.2.1 the header has no first-column caption, so data rows were one
   cell wider than the header. The ridge answer said "Lasso: no" for a row
   where lasso is actually `yes`. Fixed by left-padding the header when a data
   row is wider, and by aligning wrapped cells to the rightmost column.

8. **The sigmoid numerator was deleted.** The page cleaner treated any bare
   `1` as a page-number footer and removed the `1` above `sigmoid(z) = 1/(1+e^-z)`.
   Fixed by only dropping a bare number at the bottom of a page when it equals
   that page's printed number. All four numbered formulas are now listed in
   `index/formulas.json`.

9. **"Does k-NN scale well to big data?" was answered "Yes".** The tool used
   the "Needs feature scaling: yes" cell of Table 6.2.1, which is a different
   property, and Table A.1.1 (where the answer is "slow") was not in the first
   six hits. Fixed by requiring a yes/no table row to actually name the
   question's subject, and by doing a wider table lookup for genuine property
   comparisons. This became test question 27.

10. **Calculation answers had an extra `calculation: true` key.** The schema
    check initially only inspected a text answer, so all six calculation
    responses silently violated the exact response shape. I found it by
    validating all 27 responses, removed the extra key, and changed the check
    to inspect every response.

## What is still weak

- The no-key answerer is deliberately extractive: it is precise but not as
  conversational as an LLM. With `LLM_PROVIDER=gemini` or a local Ollama model,
  answers are phrased better but depend on that model following the grounding
  prompt; the suite should be re-run whenever the provider changes.
- Figures whose meaning lives only in the drawing (not in text or caption),
  such as the exact shape of the ROC curves, are only searchable through their
  caption. No vision model is used at runtime.
- Table answers reproduce rows with header names; wrapped cells are rejoined
  but a few long cells still appear as two fragments.
- The confidence rule is simple. A question that uses only synonyms of book
  wording may be rejected as "I don't know"; a paraphrase test with an LLM
  provider is the next thing I would add.
