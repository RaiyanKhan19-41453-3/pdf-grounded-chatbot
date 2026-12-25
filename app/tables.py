"""Parse layout-preserved PDF tables and answer questions from their cells."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .sources import public_source
from .vectorstore import tokenize

POSITIVE_VALUES = {"yes", "fast", "well", "high", "good", "smooth", "balanced",
                   "robust", "handles", "handles well"}
NEGATIVE_VALUES = {"no", "slow", "poorly", "struggles", "low", "bad", "noisy"}
VALUE_WORDS = POSITIVE_VALUES | NEGATIVE_VALUES


@dataclass
class ParsedTable:
    header: list[str]
    rows: list[list[str]]

    def column(self, index: int) -> list[str]:
        return [row[index] for row in self.rows if index < len(row)]


def parse_table(raw_lines: list[str]) -> ParsedTable:
    """Reconstruct header and rows from `pdftotext -layout` output.

    Handles wrapped headers ("Interpret-" / "ability"), wrapped cells, and
    tables whose first header column is blank (data rows are then one cell
    wider than the header and the header is padded on the left).
    """
    rows = [r for r in raw_lines if r.strip()]
    if not rows:
        return ParsedTable([], [])
    parsed = [re.split(r"\s{2,}", r.strip()) for r in rows]

    header_rows = 2 if (any(c.endswith("-") for c in parsed[0]) and len(parsed) > 1
                        and parsed[1] and parsed[1][0][:1].islower()) else 1
    header = list(parsed[0])
    if header_rows == 2:
        for j, cell in enumerate(header):
            k = j - 1  # continuation columns shift one place to the left
            if 0 <= k < len(parsed[1]) and (cell.endswith("-") or "scal" in cell.lower()):
                header[j] = cell.rstrip("-") + ("" if cell.endswith("-") else " ") + parsed[1][k]

    data: list[list[str]] = []
    for cells in parsed[header_rows:]:
        if data and len(cells) < len(header) and cells[0][:1].islower() \
                and (data[-1][0].endswith("-") or len(cells) <= 2):
            previous = data[-1]
            if previous[0].endswith("-"):
                previous[0] = previous[0].rstrip("-") + cells[0]
                extras = cells[1:]
            else:
                extras = cells
            # A wrapped row has its value in the rightmost column.
            for extra in extras:
                previous[-1] = previous[-1] + " " + extra
            continue
        data.append(list(cells))
    if not data:
        data = [header]

    if data and len(data[0]) > len(header) and not any(c.endswith("-") for c in parsed[0]):
        header = [""] * (len(data[0]) - len(header)) + header
    width = max([len(header)] + [len(row) for row in data])
    header = header + [""] * (width - len(header))
    data = [row + [""] * (width - len(row)) for row in data]
    return ParsedTable(header, data)


def format_rows(table: ParsedTable, rows: list[list[str]], count: int = 3) -> str:
    return "; ".join(
        "; ".join(f"{table.header[j] or ('Item' if j == 0 else f'col{j}')}: {cell}"
                  for j, cell in enumerate(row) if cell)
        for row in rows[:count]
    )


def _best_column(table: ParsedTable, qtokens: set[str]) -> int | None:
    scored = [(len(qtokens & set(tokenize(name))), -j, j)
              for j, name in enumerate(table.header) if name]
    if not scored:
        return None
    best = max(scored)
    return best[2] if best[0] > 0 else None


def _subject_rows(table: ParsedTable, qtokens: set[str]) -> list[list[str]]:
    return [row for row in table.rows
            if row and qtokens & set(tokenize(row[0]))]


def _value_filter(table: ParsedTable, qtokens: set[str]) -> list[list[str]]:
    """'Which algorithms are slow to scale...' -> all rows with 'slow' in that column."""
    word = next((w for w in VALUE_WORDS if w in qtokens), None)
    if word is None:
        return []
    for j, name in enumerate(table.header):
        if not (qtokens & set(tokenize(name))):
            continue
        matching = [row for row in table.rows
                    if word in set(tokenize(row[j]))]
        if matching:
            return matching
    return []


def _yes_no(table: ParsedTable, question: str, qtokens: set[str],
            lines: str, hit: dict) -> str | None:
    if not re.match(r"^(does|do|is|are|can|will)\b", question.strip().lower()):
        return None
    subjects = _subject_rows(table, qtokens)
    if not subjects:
        return None
    row = max(subjects, key=lambda r: len(qtokens & set(tokenize(" ".join(r)))))
    column = _best_column(table, qtokens)
    cell = row[column].lower() if column is not None else ""
    if cell not in VALUE_WORDS:
        cell = next((c.lower() for c in row if c.lower() in VALUE_WORDS), "")
    if not cell:
        return None
    name = (table.header[column] or "that column") if column is not None else "that column"
    positive = cell in POSITIVE_VALUES
    return (f"{'Yes' if positive else 'No'}. According to {hit['label']} "
            f"(p. {hit['page']}), the row \"{row[0]}\" gives \"{row[column] if column is not None else cell}\" "
            f"for \"{name}\". {lines}.")


def answer_from_table(question: str, hit: dict) -> dict:
    table = parse_table(hit.get("raw_lines", []))
    if not table.rows:
        return {"answer": hit["text"][:800], "sources": [public_source(hit)]}
    qtokens = set(tokenize(question))
    scored = sorted(
        ((len(qtokens & set(tokenize(" ".join(row + table.header)))), row)
         for row in table.rows), key=lambda x: x[0], reverse=True)
    best_score = scored[0][0]
    best = [row for score, row in scored if score == best_score]
    filtered = _value_filter(table, qtokens)
    if filtered:
        best = filtered
    lines = format_rows(table, best)
    prefix = f"From {hit['label']} (p. {hit['page']}, {hit['caption']}): "
    yes_no = _yes_no(table, question, qtokens, lines, hit)
    answer = yes_no or prefix + lines + "."
    return {"answer": answer, "sources": [public_source(hit)]}
