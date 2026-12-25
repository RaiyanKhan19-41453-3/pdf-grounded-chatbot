"""Parse and evaluate decision trees drawn as text in PDF figures.

The layout is a binary tree: question lines, `yes`/`no` branch lines and leaf
lines, horizontally aligned by column position. Nodes are paired with branches
by x-coordinate, so the same evaluator works for any tree drawn this way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SEGMENT = re.compile(r"\s{2,}")
THRESHOLD = re.compile(
    r"^(.+?)\s+(above|below|over|under|at least|at most)\s+(\d+(?:\.\d+)?)\s*(k|%)?\??$",
    re.I,
)
BOOL_QUESTION = re.compile(r"^([A-Za-z][A-Za-z \-]{2,})\?$")
NUM = r"(-?\d+(?:\.\d+)?)"


@dataclass(frozen=True)
class Condition:
    feature: str
    operator: str                  # "above", "below" or "boolean"
    threshold: float | None = None
    unit: str = ""
    raw: str = ""

    @classmethod
    def parse(cls, text: str) -> "Condition | None":
        clean = text.strip()
        m = THRESHOLD.match(clean)
        if m:
            feature, op, value, unit = m.groups()
            op = "above" if op in {"above", "over", "at least"} else "below"
            return cls(feature.strip().lower(), op, float(value), (unit or "").lower(), clean)
        m = BOOL_QUESTION.match(clean)
        if m:
            return cls(m.group(1).strip().lower(), "boolean", None, "", clean)
        return None


@dataclass
class Node:
    condition: Condition | None = None      # None => leaf
    yes: "Node | str" = ""
    no: "Node | str" = ""


def _segments(line: str) -> list[tuple[int, str]]:
    return [(m.start(1), m.group(1).strip())
            for m in re.finditer(r"(?:^|\s{2,})(\S.*?)(?=\s{2,}|$)", line)]


def _lines(raw_lines: list[str]) -> list[list[tuple[int, str]]]:
    return [_segments(line.rstrip()) for line in raw_lines if line.strip()]


def parse_tree(raw_lines: list[str]) -> Node | str | None:
    """Return the root of the parsed binary tree, or None if no tree is found."""
    lines = _lines(raw_lines)
    if not lines:
        return None
    # First line must be a single root question.
    first = lines[0]
    root_cond = Condition.parse(first[0][1]) if len(first) == 1 else None
    if root_cond is None:
        return None
    root = Node(root_cond)

    def attach(parent: Node, lo: float, hi: float, depth: int) -> None:
        if depth + 1 >= len(lines):
            return
        branches = [(x, t) for x, t in lines[depth] if lo <= x < hi]
        if not branches or not all(t.lower() in {"yes", "no"} for _, t in branches):
            return
        children = [(x, t) for x, t in lines[depth + 1] if lo <= x < hi]
        if len(children) != len(branches):
            return
        # Pair branch labels with child nodes by x-proximity, then order pairs
        # left-to-right so sibling windows partition the horizontal space.
        pairs = sorted(zip(branches, children), key=lambda p: abs(p[0][0] - p[1][0]))
        pairs.sort(key=lambda p: p[0][0])
        child_xs = sorted(c[0] for c in children)
        bounds = ([lo] + [(a + b) / 2 for a, b in zip(child_xs, child_xs[1:])] + [hi])
        for (_, label), (_, text), child_lo, child_hi in zip(
                [p[0] for p in pairs], [p[1] for p in pairs], bounds, bounds[1:]):
            child_cond = Condition.parse(text)
            if child_cond is not None:
                child = Node(child_cond)
                setattr(parent, label.lower(), child)
                attach(child, child_lo, child_hi, depth + 2)
            else:
                setattr(parent, label.lower(), text)

    attach(root, float("-inf"), float("inf"), 1)
    return root


def _feature_regex(feature: str) -> re.Pattern:
    parts = [re.escape(p) for p in feature.split() if p]
    return re.compile(r"\b" + r"[\s\-]+".join(parts) + r"\b", re.I)


def _condition_value(cond: Condition, question: str) -> bool | None:
    q = question.lower()
    if cond.operator == "boolean":
        words = [w for w in re.findall(r"[a-z]+", cond.feature) if w not in {"has", "have"}]
        if not words:
            return None
        if not any(re.search(r"\b" + re.escape(w) + r"\b", q) for w in words):
            return None
        negated = any(neg in q for neg in ("no " + " ".join(words),
                                           "without " + " ".join(words),
                                           "not have " + " ".join(words)))
        return not negated

    if cond.threshold is None:
        return None
    match = _feature_regex(cond.feature).search(q)
    if not match:
        return None
    tail = q[match.end():match.end() + 60]
    num = re.search(NUM, tail)
    if not num:
        return None
    value = float(num.group(1))
    if cond.unit == "k" and value >= 1000:      # "50000" meaning 50k
        value /= 1000
    direction = re.search(r"\b(above|over|at least|below|under)\b",
                          tail[:num.start()].lower())
    numeric_value = (value > cond.threshold if cond.operator == "above"
                     else value < cond.threshold)
    if direction is None:
        return numeric_value
    word = direction.group(1)
    asserted = (cond.operator == "above" if word in {"above", "over", "at least"}
                else cond.operator == "below")
    # "Income above 40k" names the branch; a conflicting numeric value is a
    # typo in the question rather than a reason to take the opposite branch.
    return asserted


def evaluate(root: Node | str, question: str) -> tuple[str, list[str]] | None:
    """Walk the tree; return (leaf, path steps) or None if undetermined."""
    node = root
    steps: list[str] = []
    seen: set[int] = set()
    while isinstance(node, Node):
        if id(node) in seen:
            return None
        seen.add(id(node))
        assert node.condition is not None
        decision = _condition_value(node.condition, question)
        if decision is None:
            return None
        branch = "yes" if decision else "no"
        steps.append(f"{node.condition.raw} -> {branch}")
        node = getattr(node, branch)
    if isinstance(node, str) and node:
        return node, steps
    return None


def answer_from_figure(question: str, raw_lines: list[str], label: str, page: int) -> dict | None:
    """Answer a scenario question by tracing the drawn decision tree."""
    root = parse_tree(raw_lines)
    if root is None:
        return None
    outcome = evaluate(root, question)
    if outcome is None:
        return None
    leaf, steps = outcome
    return {
        "answer": (f"{leaf}. Following the path in {label} (p. {page}): "
                   + "; ".join(steps) + f"; that path ends at {leaf}."),
        "path": steps,
        "leaf": leaf,
    }
