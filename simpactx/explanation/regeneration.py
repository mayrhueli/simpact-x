"""Self-correcting regeneration loop (SIMPACT-X core).

Each round:
  1. Explainer LLM generates a natural-language explanation from local SHAP values.
  2. EF validator (deterministic): compute Explanation Fidelity against SHAP ground truth.
  3. If EF is below threshold, feed back the exact wrong-direction features and
     missing top-k features and regenerate with targeted feedback.

Feedback is entirely deterministic — derived from SHAP values, not from a second LLM.
The explainer is the only LLM role in this pipeline.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from simpactx.fidelity.explanation_fidelity import (
    EFResult,
    compute_explanation_fidelity,
)

EF_THRESHOLD = 0.7
MAX_ROUNDS = 3


@dataclass
class RegenerationRound:
    round_idx: int
    explanation: str
    ef: Optional[EFResult] = None


@dataclass
class RegenerationResult:
    explanation: str
    ef: Optional[EFResult]
    rounds_used: int
    converged: bool
    latency_s: float
    history: list[RegenerationRound] = field(default_factory=list)


def build_shap_explanation_prompt(
    shap_local: dict[str, float],
    feature_names: list[str],
    domain_context: str,
    instance_values: dict[str, float] | None = None,
    predicted_value: float | None = None,
    top_k: int = 3,
    sr_explanation: str | None = None,
    prototypes=None,           # list[Prototype] from simpactx.impact.prototypes
    target_unit: str = "",
) -> str:
    """Build the base prompt for local SHAP explanation generation.

    Optionally enriches the prompt with:
    - sr_explanation: the globally faithful SR description (from the symex
      refinement loop), giving the LLM a verified mechanistic backbone.
    - prototypes: nearest training examples for contextualisation.
    """
    ranked = sorted(shap_local.items(), key=lambda kv: abs(kv[1]), reverse=True)
    shap_lines = []
    for name, value in ranked[: max(top_k, 3)]:
        direction = "pushes the prediction up" if value > 0 else "pushes the prediction down"
        shap_lines.append(f"  - {name}: SHAP={value:+.4f} ({direction})")

    parts = [f"Domain context:\n{domain_context.strip()}\n"]
    if instance_values:
        inst = ", ".join(f"{k}={v:.3f}" for k, v in instance_values.items())
        parts.append(f"Instance being explained:\n  {inst}\n")
    if predicted_value is not None:
        parts.append(f"Predicted value: {predicted_value:.4f}\n")

    # Mechanistic backbone from the SR refinement loop (symex → SIMPACT-X bridge).
    if sr_explanation:
        parts.append(
            "Mathematically validated global model explanation:\n"
            f"{sr_explanation.strip()}\n"
            "(Use this as the mechanistic backbone — do not contradict it.)\n"
        )

    parts.append("Feature attributions (local SHAP):\n" + "\n".join(shap_lines) + "\n")

    if prototypes:
        # Show only the top-k SHAP features in each prototype to keep the sentence focused.
        top_feat_names = [name for name, _ in ranked[:max(top_k, 3)]]
        unit_str = f" {target_unit}" if target_unit else ""
        proto_lines = []
        for i, p in enumerate(prototypes, start=1):
            fvals = ", ".join(
                f"{name}={p.feature_values[name]:.2f}"
                for name in top_feat_names
                if name in p.feature_values
            )
            proto_lines.append(
                f"  Example {i} (distance {p.distance_to_instance:.2f}): "
                f"{fvals}, outcome {p.target_value:.1f}{unit_str}"
            )
        parts.append("Similar training examples:\n" + "\n".join(proto_lines) + "\n")

    parts.append(
        "Task: Write one plain-prose paragraph for a non-expert reader explaining "
        "this prediction.\n\n"
        "Requirements:\n"
        f"- Mention all {min(top_k, len(ranked))} most important features by name.\n"
        "- For each, state clearly whether it increases or decreases the prediction "
        "(must match the SHAP sign).\n"
        "- Mention features in order of importance (largest |SHAP| first).\n"
        + ("- Reference the most similar prototype to contextualise the prediction.\n"
           if prototypes else "")
        + "- Do not invent relationships that are not in the attributions.\n"
        "- No bullet points, no LaTeX, no markdown.\n"
    )
    return "\n".join(parts)


def build_regeneration_prompt(
    base_prompt: str,
    previous_explanation: str,
    ef_feedback: str,
) -> str:
    feedback = ef_feedback or "The explanation did not meet the quality bar."
    return (
        f"{base_prompt}\n"
        f"Your previous attempt:\n{previous_explanation.strip()}\n\n"
        f"Validation found these errors (fix all of them):\n{feedback}\n\n"
        "Rewrite the explanation from scratch, correcting every issue listed above. "
        "Output only the corrected paragraph.\n"
    )


def _ef_feedback_text(ef: EFResult, shap_local: dict[str, float]) -> str:
    lines: list[str] = []
    for name in ef.wrong_direction_features:
        actual = "increases" if shap_local.get(name, 0) > 0 else "decreases"
        lines.append(
            f"- The stated direction for '{name}' is wrong: it actually {actual} the prediction."
        )
    for name in ef.missing_top_k_features:
        lines.append(f"- The important feature '{name}' is not mentioned at all.")
    if ef.rank_correlation < 0:
        lines.append(
            "- Features are mentioned in roughly reverse order of importance; "
            "mention the most important feature first."
        )
    return "\n".join(lines)


def regeneration_loop(
    shap_local: dict[str, float],
    feature_names: list[str],
    domain_context: str,
    explainer,
    instance_values: dict[str, float] | None = None,
    predicted_value: float | None = None,
    use_validator: bool = True,
    max_rounds: int = MAX_ROUNDS,
    ef_threshold: float = EF_THRESHOLD,
    top_k: int = 3,
    sr_explanation: str | None = None,
    prototypes=None,
) -> RegenerationResult:
    """Self-correcting local explanation loop (SIMPACT-X).

    The explainer LLM generates a natural-language explanation.  Feedback is
    computed deterministically from SHAP: direction errors and missing top-k
    features are fed back verbatim so the LLM can correct them.

    sr_explanation: globally faithful SR description from the symex refinement
      loop.  When provided, it is embedded in the prompt as a mechanistic
      backbone.
    prototypes: nearest training examples (from find_prototypes) for context.
    """
    t0 = time.monotonic()
    base_prompt = build_shap_explanation_prompt(
        shap_local=shap_local,
        feature_names=feature_names,
        domain_context=domain_context,
        instance_values=instance_values,
        predicted_value=predicted_value,
        top_k=top_k,
        sr_explanation=sr_explanation,
        prototypes=prototypes,
    )

    history: list[RegenerationRound] = []
    prompt = base_prompt
    best_explanation = ""
    best_ef: Optional[EFResult] = None
    best_score = -1.0

    for round_idx in range(max_rounds):
        explanation = explainer.generate(prompt).text

        ef: Optional[EFResult] = None
        if use_validator:
            ef = compute_explanation_fidelity(
                explanation, shap_local, feature_names, k=top_k
            )

        history.append(RegenerationRound(round_idx, explanation, ef))

        score = ef.composite if ef is not None else 0.0
        if score > best_score:
            best_score = score
            best_explanation = explanation
            best_ef = ef

        ef_ok = (not use_validator) or (ef is not None and ef.composite >= ef_threshold)
        if ef_ok:
            return RegenerationResult(
                explanation=explanation,
                ef=ef,
                rounds_used=round_idx + 1,
                converged=True,
                latency_s=time.monotonic() - t0,
                history=history,
            )

        ef_fb = _ef_feedback_text(ef, shap_local) if ef is not None else ""
        prompt = build_regeneration_prompt(base_prompt, explanation, ef_fb)

    return RegenerationResult(
        explanation=best_explanation,
        ef=best_ef,
        rounds_used=max_rounds,
        converged=False,
        latency_s=time.monotonic() - t0,
        history=history,
    )