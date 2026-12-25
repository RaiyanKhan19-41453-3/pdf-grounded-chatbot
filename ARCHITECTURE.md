# Architecture

```
                         INDEX TIME  (docker compose --profile tools run --rm ingest)
   Machine_Learning_Essentials.pdf
              |
              | pdftotext -layout, per PDF page 5..48
              v
   +-------------------------------------------+
   | extraction.py: typed blocks              |
   | text | table | figure | formula |        |
   | definition | worked_example | key_idea   |
   | each tagged: section, PDF page, label    |
   +-------------------------------------------+
              |  (atomic: never split a table / figure / formula)
              v
   chunking.py  ->  ~850-char prose chunks + whole structured blocks
              |
              +----> index/chunks.json           (committed, readable)
              +----> index/figure_descriptions.json (committed, no vision model needed)
              |
              | embeddings.py: 4096-d hash of word/bigram/char n-grams
              v
   vectorstore.py  ->  FAISS IndexFlatIP + BM25  ->  index/faiss.index, vectors.npy, bm25.pkl


                         QUERY TIME  (POST /ask)
   {"question": "..."}
              |
              v
   main.py (Pydantic validation; empty / malformed -> 422)
              |
              v
   vectorstore.search()   cosine (FAISS) + BM25 hybrid -> top 6 chunks
              |
              v
   confidence too low? ---------------------------> {"answer": "I don't know...", "sources": []}
              |
              v
   calculator.try_calculate()   (only if the formula/constants are in the chunks)
              |  yes -> Python arithmetic + working + sources
              |  no
              v
   llm.generate()  [if LLM_PROVIDER is set]
              |  Gemini / OpenAI-compatible / local Ollama; context = chunks only
              |  failure -> fall through
              v
   deterministic fallback: best table rows / figure text / sentences
              |
              v
   {"answer": "...", "sources": [{section, page, type, label}, ...]}
```

## Why these edges exist

- **Layout text before anything else.** The hard cases are
  about tables, figures and numbers. A plain text dump destroys the first two;
  `-layout` preserves them. `extraction.py` is the only place that touches the
  PDF, so a parsing bug can be fixed without touching retrieval.
- **Atomic chunks.** Chunking by raw character count would cut a table between
  its header and its rows. Labels carry the section number, so a figure that
  lands on the next page still gets the right citation.
- **Hybrid retrieval.** The hash embedder is deterministic and offline; BM25 is
  added because embedded questions often repeat a rare literal token (a table
  label or "lasso") that dense vectors blur.
- **One source of truth.** Every answer path receives the same retrieved
  chunks. The LLM prompt and the extractive fallback both refuse to use outside
  knowledge, and the calculator verifies its constants against the chunks.
