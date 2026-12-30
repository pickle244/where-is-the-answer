"""SQuAD v1.1 answer normalization, exact match and token-level F1 (official definitions)."""
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation, articles (a/an/the) and extra whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(prediction: str, ground_truth: str) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(ground_truth).split()
    common = Counter(pred) & Counter(gold)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred)
    recall = num_same / len(gold)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truths: list[str]) -> float:
    return float(max(normalize_answer(prediction) == normalize_answer(g) for g in ground_truths))


def f1(prediction: str, ground_truths: list[str]) -> float:
    return max(_f1(prediction, g) for g in ground_truths)


def contains_answer(output: str, ground_truths: list[str]) -> float:
    """1.0 if any normalized gold answer appears in the normalized output as whole words.

    This is the accuracy measure of Liu et al. (2024), "Lost in the Middle". Unlike EM it
    does not penalize verbose but correct answers ("2,249 yards." for "2,249"). Matching is
    on whole words, so "gold" does not match "golden". Empty gold answers never match.
    """
    out = f" {normalize_answer(output)} "
    for g in ground_truths:
        g = normalize_answer(g)
        if g and f" {g} " in out:
            return 1.0
    return 0.0
