"""Explanation Fidelity (EF): does the text reproduce the SHAP attribution?

direction_accuracy  fraction of mentioned features whose stated direction
                    (up/down) matches the sign of the local SHAP value
top_k_coverage      fraction of the top-k |SHAP| features mentioned in the text
rank_correlation    Spearman correlation between order of first mention and
                    |SHAP| ranking

composite = (direction_accuracy + top_k_coverage + (rank_correlation + 1) / 2) / 3

Directions are found by regex in a fixed character window, so negations
("not lower" reads as down) and non-English text are not handled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

DEFAULT_WINDOW = 80

_UP_WORDS = [
    "increases", "increase", "increasing", "increased",
    "raises", "raise", "raised", "rises", "rise", "rising",
    "higher", "larger", "grows", "grow", "growing",
    "boosts", "boost", "amplifies", "amplify",
    "positive", "positively", "upward", "up",
    "pushes the prediction up", "drives up",
]
_DOWN_WORDS = [
    "decreases", "decrease", "decreasing", "decreased",
    "lowers", "lower", "lowered", "drops", "drop", "dropping",
    "falls", "fall", "falling", "reduces", "reduce", "reduced", "reducing",
    "smaller", "shrinks", "shrink",
    "negative", "negatively", "downward", "down",
    "pushes the prediction down", "drives down",
]

_UP_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in _UP_WORDS) + r")\b", re.IGNORECASE)
_DOWN_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in _DOWN_WORDS) + r")\b", re.IGNORECASE)


@dataclass
class EFResult:
    direction_accuracy: float
    top_k_coverage: float
    rank_correlation: float
    composite: float
    k: int
    wrong_direction_features: list[str]
    missing_top_k_features: list[str]


def _feature_pattern(name: str) -> re.Pattern:
    # "wall_area" also matches "wall area"
    escaped = re.escape(name).replace("_", "[_ ]")
    return re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)


def find_mentions(text: str, feature_names: list[str]) -> dict[str, int]:
    """Position of the first mention of each feature; absent features omitted."""
    mentions = {}
    for name in feature_names:
        m = _feature_pattern(name).search(text)
        if m:
            mentions[name] = m.start()
    return mentions


def extract_feature_directions(
    text: str,
    feature_names: list[str],
    window: int = DEFAULT_WINDOW,
) -> dict[str, str | None]:
    """Stated direction per feature ("up", "down" or None), from the direction
    words in a character window around the first mention."""
    directions = {}
    for name in feature_names:
        m = _feature_pattern(name).search(text)
        if not m:
            directions[name] = None
            continue

        start = max(0, m.start() - 20)
        end = min(len(text), m.end() + window)
        segment = text[start:end]
        anchor = m.start() - start

        # The direction verb usually follows the feature ("bmi increases ...").
        # Prefer matches after the mention; otherwise the verb of the previous
        # clause would win on raw distance.
        forward = []
        backward = []
        for regex, label in ((_UP_RE, "up"), (_DOWN_RE, "down")):
            for km in regex.finditer(segment):
                bucket = forward if km.start() >= anchor else backward
                bucket.append((abs(km.start() - anchor), label))

        if forward:
            directions[name] = min(forward)[1]
        elif backward:
            directions[name] = min(backward)[1]
        else:
            directions[name] = None
    return directions


def direction_accuracy(
    directions: dict[str, str | None],
    shap_local: dict[str, float],
) -> tuple[float, list[str]]:
    """Accuracy over features with a stated direction and non-zero SHAP,
    plus the features whose direction is wrong."""
    correct = 0
    total = 0
    wrong = []
    for name, stated in directions.items():
        if stated is None:
            continue
        shap_val = shap_local.get(name, 0.0)
        if shap_val == 0.0:
            continue
        expected = "up" if shap_val > 0 else "down"
        total += 1
        if stated == expected:
            correct += 1
        else:
            wrong.append(name)
    if total == 0:
        return 0.0, wrong
    return correct / total, wrong


def top_k_features(shap_local: dict[str, float], k: int) -> list[str]:
    ranked = sorted(shap_local.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return [name for name, _ in ranked[:k]]


def top_k_coverage(
    mentions: dict[str, int],
    shap_local: dict[str, float],
    k: int,
) -> tuple[float, list[str]]:
    """Fraction of the top-k |SHAP| features mentioned, plus the missing ones."""
    top = top_k_features(shap_local, k)
    if not top:
        return 0.0, []
    missing = [f for f in top if f not in mentions]
    return (len(top) - len(missing)) / len(top), missing


def text_rank_correlation(
    mentions: dict[str, int],
    shap_local: dict[str, float],
) -> float:
    """Spearman correlation between first-mention order and |SHAP| ranking
    over the mentioned features. 0.0 when fewer than 2 are mentioned."""
    common = [f for f in mentions if f in shap_local]
    if len(common) < 2:
        return 0.0
    mention_order = np.array([mentions[f] for f in common])
    shap_rank_key = np.array([-abs(shap_local[f]) for f in common])
    rho, _ = spearmanr(mention_order, shap_rank_key)
    return 0.0 if np.isnan(rho) else float(rho)


def compute_explanation_fidelity(
    text: str,
    shap_local: dict[str, float],
    feature_names: list[str],
    k: int = 3,
    window: int = DEFAULT_WINDOW,
) -> EFResult:
    k = min(k, len([f for f in feature_names if f in shap_local]) or len(feature_names))

    mentions = find_mentions(text, feature_names)
    directions = extract_feature_directions(text, feature_names, window=window)

    d_acc, wrong = direction_accuracy(directions, shap_local)
    coverage, missing = top_k_coverage(mentions, shap_local, k)
    rho_text = text_rank_correlation(mentions, shap_local)

    composite = (d_acc + coverage + (rho_text + 1) / 2) / 3

    return EFResult(
        direction_accuracy=d_acc,
        top_k_coverage=coverage,
        rank_correlation=rho_text,
        composite=float(composite),
        k=k,
        wrong_direction_features=wrong,
        missing_top_k_features=missing,
    )