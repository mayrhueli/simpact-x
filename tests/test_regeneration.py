"""Loop-logic tests for the self-correcting regeneration loop.

These use minimal in-test stubs that satisfy the .generate() protocol —
they test control flow (convergence, retry, thresholds), not LLM quality.
Tests requiring real generation quality run against live containers and
are skipped when unreachable (CLAUDE.md policy)."""
from types import SimpleNamespace

from simpactx.explanation.regeneration import (
    build_shap_explanation_prompt,
    regeneration_loop,
)

FEATURES = ["bmi", "age"]
SHAP = {"bmi": 1.0, "age": -0.5}

GOOD_TEXT = ("Higher bmi increases the prediction, while higher age "
             "decreases it.")
BAD_TEXT = "The weather was nice that day."


class StubClient:
    """Returns queued responses; repeats the last one when exhausted."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        text = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return SimpleNamespace(text=text)


class TestConvergence:
    def test_good_first_attempt_converges_in_one_round(self):
        result = regeneration_loop(
            SHAP, FEATURES, "ctx", explainer=StubClient([GOOD_TEXT]),
        )
        assert result.converged
        assert result.rounds_used == 1
        assert result.ef.composite >= 0.7

    def test_bad_then_good_uses_two_rounds(self):
        explainer = StubClient([BAD_TEXT, GOOD_TEXT])
        result = regeneration_loop(
            SHAP, FEATURES, "ctx", explainer=explainer,
        )
        assert result.converged
        assert result.rounds_used == 2
        # Round 2 prompt must contain feedback about the failed attempt.
        assert "previous attempt" in explainer.prompts[1]
        assert "bmi" in explainer.prompts[1]

    def test_never_good_exhausts_max_rounds_and_returns_best(self):
        result = regeneration_loop(
            SHAP, FEATURES, "ctx", explainer=StubClient([BAD_TEXT]),
            max_rounds=3,
        )
        assert not result.converged
        assert result.rounds_used == 3
        assert len(result.history) == 3


class TestAblationToggles:
    def test_single_pass_stops_after_one_round_even_if_bad(self):
        result = regeneration_loop(
            SHAP, FEATURES, "ctx", explainer=StubClient([BAD_TEXT]),
            max_rounds=1,
        )
        assert result.rounds_used == 1
        assert not result.converged

    def test_no_validator_always_converges_in_one_round(self):
        result = regeneration_loop(
            SHAP, FEATURES, "ctx",
            explainer=StubClient([BAD_TEXT]),
            use_validator=False,
        )
        assert result.converged
        assert result.ef is None


class TestPrompt:
    def test_initial_prompt_lists_features_with_shap_directions(self):
        prompt = build_shap_explanation_prompt(SHAP, FEATURES, "Medical data.")
        assert "bmi" in prompt and "up" in prompt
        assert "age" in prompt and "down" in prompt
        assert "Medical data." in prompt
