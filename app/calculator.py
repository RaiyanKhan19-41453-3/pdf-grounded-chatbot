"""Deterministic arithmetic from formulas and constants present in retrieved chunks.

Every formula is declared as a `FormulaSpec` with:
- context groups: phrases that must appear in the retrieved chunks (grounding check),
- question patterns: where the numeric inputs come from,
- a safe AST expression evaluated in Python (`expressions.evaluate`).

The LLM never performs arithmetic. If a required phrase is not in the context
or an input cannot be parsed, no calculation is attempted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .expressions import evaluate
from .sources import public_source

NUM = r"(-?\d+(?:\.\d+)?)"


def normalize(text: str) -> str:
    return text.replace("−", "-").replace("–", "-").replace("×", "*")


def find_number(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text, re.I)
    return float(m.group(1)) if m else None


def relevant(hits: list[dict], needle: str, count: int = 2) -> list[dict]:
    """Cite the chunks that actually contain the formula/constants used."""
    chosen = [h for h in hits if needle.lower() in h["text"].lower()]
    return [public_source(h) for h in (chosen[:count] or hits[:count])]


@dataclass(frozen=True)
class FormulaSpec:
    name: str
    question_markers: tuple[str, ...]           # all must appear in the question
    context_groups: tuple[tuple[str, ...], ...] # each group must match the context
    question_values: dict[str, str]             # variable -> regex on the question
    context_values: dict[str, str] = field(default_factory=dict)  # variable -> regex on context
    expression: str = ""
    cite_needle: str = ""
    render: str = ""                            # callable name resolved below


SPECS: tuple[FormulaSpec, ...] = (
    FormulaSpec(
        name="house_price",
        question_markers=("house",),
        context_groups=(("intercept of",), ("on area",), ("on age",)),
        question_values={
            "area": r"(" + NUM + r")\s*(?:m2|m²|square metres?)",
            "age": r"(" + NUM + r")\s*(?:years? old|years?)",
        },
        context_values={
            "intercept": r"intercept of\s*(" + NUM + r")",
            "area_w": r"weight of\s*(" + NUM + r")\s*on area",
            "age_w": r"weight of\s*(" + NUM + r")\s*on age",
        },
        expression="intercept + area_w * area + age_w * age",
        cite_needle="A model for house prices",
        render="house_price",
    ),
    FormulaSpec(
        name="bayes",
        question_markers=("test", "disease"),
        context_groups=(("a disease affects",),),
        question_values={
            "prior_pct": r"disease affects\s*(" + NUM + r")\s*%",
            "sens_pct": r"sensitivity\s*(" + NUM + r")\s*%",
            "fpr_pct": r"false positive rate\s*(" + NUM + r")\s*%",
        },
        expression="(sens * prior) / (sens * prior + fpr * (1 - prior))",
        cite_needle="A disease affects",
        render="bayes",
    ),
    FormulaSpec(
        name="sigmoid",
        question_markers=("sigmoid",),
        context_groups=(("1/(1 + e", "1 + e-"),),
        question_values={"z": r"(?:z\s*=\s*|sigmoid(?:\s+of)?\s*)(" + NUM + r")"},
        expression="1 / (1 + exp(-z))",
        cite_needle="1/(1 + e",
        render="sigmoid",
    ),
    FormulaSpec(
        name="gradient_descent",
        question_markers=("gradient descent", "learning rate"),
        context_groups=(("new weights = old weights",), ("learning rate", "gradient")),
        question_values={
            "old": r"(?:old\s+(?:weights?|value)\s*(?:of|=|is)?\s*)(" + NUM + r")",
            "rate": r"(?:learning\s+rate\s*(?:of|=|is)?\s*)(" + NUM + r")",
            "grad": r"(?:gradient\s*(?:of|=|is)?\s*)(" + NUM + r")",
        },
        expression="old - rate * grad",
        cite_needle="new weights = old weights",
        render="gradient_descent",
    ),
    FormulaSpec(
        name="confusion",
        question_markers=("precision",),
        context_groups=(("TP / (TP + FP)",),),
        question_values={
            "tp": r"\btp\s*[=:]\s*(" + NUM + r")",
            "fp": r"\bfp\s*[=:]\s*(" + NUM + r")",
        },
        expression="tp / (tp + fp)",
        cite_needle="TP / (TP + FP)",
        render="confusion",
    ),
)


def _render(spec: FormulaSpec, variables: dict[str, float], value: float) -> str:
    if spec.render == "house_price":
        working = (f"{variables['intercept']:g} + ({variables['area_w']:g} x "
                   f"{variables['area']:g}) + ({variables['age_w']:g} x "
                   f"{variables['age']:g}) = {value:g} thousand dollars")
        return (f"Using the book's worked model (intercept {variables['intercept']:g}, "
                f"area weight {variables['area_w']:g}, age weight {variables['age_w']:g}): "
                f"{working}, i.e. ${value * 1000:,.0f}.")
    if spec.render == "bayes":
        return (f"Using Bayes' theorem (posterior = sensitivity x prior / evidence): "
                f"({variables['sens']:g} x {variables['prior']:g}) / "
                f"(({variables['sens']:g} x {variables['prior']:g}) + "
                f"({variables['fpr']:g} x {1 - variables['prior']:g})) = {value:.4f}, "
                f"about {value * 100:.0f}%. Because the condition is rare, a positive "
                f"test is a true case only about {value * 100:.0f}% of the time.")
    if spec.render == "sigmoid":
        return (f"From the book's sigmoid sigma(z) = 1/(1 + e^-z): "
                f"sigma({variables['z']:g}) = 1/(1 + e^-{variables['z']:g}) = {value:.4f}.")
    if spec.render == "gradient_descent":
        return (f"Using the book's update rule (new = old - learning rate x gradient): "
                f"{variables['old']:g} - ({variables['rate']:g} x {variables['grad']:g}) "
                f"= {value:g}.")
    if spec.render == "confusion":
        return (f"From Table 5.3.2: precision = TP/(TP+FP) = "
                f"{variables['tp']:g}/({variables['tp']:g}+{variables['fp']:g}) = {value:.3f}.")
    raise ValueError(spec.render)


def try_calculate(question: str, hits: list[dict]) -> dict | None:
    q = normalize(question.lower())
    context = normalize("\n".join(h["text"] for h in hits)).lower()
    for spec in SPECS:
        if not all(marker in q for marker in spec.question_markers):
            continue
        if not all(any(phrase.lower() in context for phrase in group)
                   for group in spec.context_groups):
            continue
        values: dict[str, float] = {}
        for name, pattern in spec.question_values.items():
            num = find_number(q, pattern)
            if num is None:
                break
            values[name] = num
        else:
            for name, pattern in spec.context_values.items():
                num = find_number(context, pattern)
                if num is None:
                    break
                values[name] = num
            else:
                if spec.name == "bayes":
                    values["prior"] = values.pop("prior_pct") / 100
                    values["sens"] = values.pop("sens_pct") / 100
                    values["fpr"] = values.pop("fpr_pct") / 100
                try:
                    value = evaluate(spec.expression, values)
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                return {"answer": _render(spec, values, value),
                        "sources": relevant(hits, spec.cite_needle)}
    return None
