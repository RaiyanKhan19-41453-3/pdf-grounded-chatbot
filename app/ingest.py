"""Build the index and committed, human-readable extraction artifacts."""
from __future__ import annotations

import json
from collections import Counter

from . import config
from .chunking import build_chunks
from .extraction import extract_all, extract_formulas
from .vectorstore import Store


def main() -> None:
    blocks = extract_all()
    chunks = build_chunks(blocks)
    Store.build(chunks, config.EMBEDDINGS)

    index = config.INDEX_DIR
    index.mkdir(parents=True, exist_ok=True)
    with open(index / "figure_descriptions.json", "w", encoding="utf-8") as f:
        json.dump([
            {"label": b.label, "caption": b.caption, "page": b.page,
             "section": b.section, "description": b.text}
            for b in blocks if b.type == "figure"
        ], f, indent=2, ensure_ascii=False)
    with open(index / "formulas.json", "w", encoding="utf-8") as f:
        json.dump(extract_formulas(), f, indent=2, ensure_ascii=False)

    print(f"PDF pages {config.FIRST_PDF_PAGE}-{config.LAST_PDF_PAGE}")
    print("Blocks:", dict(Counter(b.type for b in blocks)))
    print("Chunks:", dict(Counter(c.type for c in chunks)), "total", len(chunks))
    print("Saved to", index)


if __name__ == "__main__":
    main()
