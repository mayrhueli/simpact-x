"""Explanation Fidelity (EF): does the natural-language text faithfully
reproduce the SHAP attribution of the model?

Sub-scores
----------
direction_accuracy (D_acc) : fraction of mentioned features whose stated
                             direction (up/down) matches the local SHAP sign.
top_k_coverage (C_k)       : fraction of the top-k |SHAP| features that are
                             mentioned anywhere in the text.
rank_correlation (rho_text): Spearman correlation between the order of first
                             mention in the text and the |SHAP| ranking.

composite EF = ( D_acc + C_k + (rho_text+1)/2 ) / 3   in [0, 1]

Known limitation (paper, L1): direction extraction uses regex over a fixed
character window — it fails on negation patterns ("not lower" reads as down)
and on non-English text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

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
    directions: dict[str, Optional[str]] = field(default_factory=dict)
    mentioned_features: list[str] = field(default_factory=list)
    wrong_direction_features: list[str] = field(default_factory=list)
    missing_top_k_features: list[str] = field(default_factory=list)


def _feature_pattern(name: str) -> re.Pattern:
    # Allow "wall_area" to match "wall area" as well.  Note: re.escape does
    # not escape underscores (Python >= 3.7), so replace them directly.
    escaped = re.escape(name).replace("_", "[_ ]")
    return re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)


def find_mentions(text: str, feature_names: list[str]) -> dict[str, int]:
    """Position of the first mention of each feature; absent features omitted."""
    mentions: dict[str, int] = {}
    for name in feature_names:
        m = _feature_pattern(name).search(text)
        if m:
            mentions[name] = m.start()
    return mentions


def extract_feature_directions(
    text: str,
    feature_names: list[str],
    window: int = DEFAULT_WINDOW,
) -> dict[str, Optional[str]]:
    """Extract stated direction per feature via regex over a fixed character
    window around the first mention.  Returns "up", "down", or None.

    Limitation L1: negations within the window are not handled — "not lower"
    is read as "down".
    """
    directions: dict[str, Optional[str]] = {}
    for name in feature_names:
        m = _feature_pattern(name).search(text)
        if not m:
            directions[name] = None
            continue

        start = max(0, m.start() - 20)
        end = min(len(text), m.end() + window)
        segment = text[start:end]
        anchor = m.start() - start

        # In English prose the direction verb almost always follows the
        # feature mention ("bmi increases ...").  Prefer forward matches;
        # fall back to the short lookback only when nothing follows —
        # otherwise the previous clause's verb wins on raw distance.
        forward: list[tuple[int, str]] = []
        backward: list[tuple[int, str]] = []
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
    directions: dict[str, Optional[str]],
    shap_local: dict[str, float],
) -> tuple[float, list[str]]:
    """Accuracy over features with an extracted direction and non-zero SHAP.
    Also returns the list of wrong-direction features (for feedback prompts)."""
    correct = 0
    total = 0
    wrong: list[str] = []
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
    """Fraction of top-k |SHAP| features mentioned; plus the missing ones."""
    top = top_k_features(shap_local, k)
    if not top:
        return 0.0, []
    missing = [f for f in top if f not in mentions]
    return (len(top) - len(missing)) / len(top), missing


def text_rank_correlation(
    mentions: dict[str, int],
    shap_local: dict[str, float],
) -> float:
    """Spearman correlation between first-mention order and |SHAP| ranking,
    restricted to mentioned features.  0.0 when fewer than 2 are mentioned."""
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
        directions=directions,
        mentioned_features=sorted(mentions, key=mentions.get),
        wrong_direction_features=wrong,
        missing_top_k_features=missing,
    )
