"""Self-correcting loop for local explanations.

Each round the LLM writes an explanation from the local SHAP values. The
explanation fidelity (EF) of the text is computed against those SHAP values.
Below the threshold, the wrong directions and missing features are fed back
and the LLM writes the explanation again. The feedback is computed, there is
no second LLM.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from simpactx.fidelity.explanation_fidelity import EFResult, compute_explanation_fidelity

EF_THRESHOLD = 0.7
MAX_ROUNDS = 3


@dataclass
class RegenerationResult:
    explanation: str
    ef: EFResult | None
    rounds_used: int
    converged: bool
    latency_s: float


def build_shap_explanation_prompt(
    shap_local: dict[str, float],
    domain_context: str,
    instance_values: dict[str, float] | None = None,
    predicted_value: float | None = None,
    top_k: int = 3,
    sr_explanation: str | None = None,
    prototypes=None,
) -> str:
    """Prompt for the first round. sr_explanation is the validated global
    explanation of the SR model, prototypes are similar training rows."""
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

    if sr_explanation:
        parts.append(
            "Mathematically validated global model explanation:\n"
            f"{sr_explanation.strip()}\n"
            "(Use this as the mechanistic backbone — do not contradict it.)\n"
        )

    parts.append("Feature attributions (local SHAP):\n" + "\n".join(shap_lines) + "\n")

    if prototypes:
        top_feat_names = [name for name, _ in ranked[: max(top_k, 3)]]
        proto_lines = []
        for i, p in enumerate(prototypes, start=1):
            fvals = ", ".join(
                f"{name}={p.feature_values[name]:.2f}"
                for name in top_feat_names
                if name in p.feature_values
            )
            proto_lines.append(
                f"  Example {i} (distance {p.distance_to_instance:.2f}): "
                f"{fvals}, outcome {p.target_value:.1f}"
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


def build_regeneration_prompt(base_prompt: str, previous_explanation: str, ef_feedback: str) -> str:
    feedback = ef_feedback or "The explanation did not meet the quality bar."
    return (
        f"{base_prompt}\n"
        f"Your previous attempt:\n{previous_explanation.strip()}\n\n"
        f"Validation found these errors (fix all of them):\n{feedback}\n\n"
        "Rewrite the explanation from scratch, correcting every issue listed above. "
        "Output only the corrected paragraph.\n"
    )


def ef_feedback_text(ef: EFResult, shap_local: dict[str, float]) -> str:
    lines = []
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
    """Generate a local explanation, regenerating with EF feedback until
    EF >= ef_threshold or max_rounds is used up; then the best round is returned.

    explainer needs a generate(prompt) method returning an object with .text.
    With use_validator=False the first explanation is returned unchecked.
    """
    t0 = time.monotonic()
    base_prompt = build_shap_explanation_prompt(
        shap_local=shap_local,
        domain_context=domain_context,
        instance_values=instance_values,
        predicted_value=predicted_value,
        top_k=top_k,
        sr_explanation=sr_explanation,
        prototypes=prototypes,
    )

    prompt = base_prompt
    best_explanation = ""
    best_ef = None
    best_score = -1.0

    for round_idx in range(max_rounds):
        explanation = explainer.generate(prompt).text

        if not use_validator:
            return RegenerationResult(explanation, None, 1, True, time.monotonic() - t0)

        ef = compute_explanation_fidelity(explanation, shap_local, feature_names, k=top_k)
        if ef.composite > best_score:
            best_score = ef.composite
            best_explanation = explanation
            best_ef = ef

        if ef.composite >= ef_threshold:
            return RegenerationResult(explanation, ef, round_idx + 1, True, time.monotonic() - t0)

        prompt = build_regeneration_prompt(
            base_prompt, explanation, ef_feedback_text(ef, shap_local)
        )

    return RegenerationResult(best_explanation, best_ef, max_rounds, False, time.monotonic() - t0)