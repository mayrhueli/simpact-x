"""Integration tests for the ECXAI→SIMPACT-X bridge in regeneration_loop.

Verifies that sr_explanation and prototypes are embedded in the prompt,
and that the regeneration loop behaves correctly when used with the full
context from run_instance.
"""
from types import SimpleNamespace

import pytest

from simpactx.explanation.regeneration import (
    build_shap_explanation_prompt,
    regeneration_loop,
)

FEATURES = ["bmi", "age"]
SHAP = {"bmi": 1.5, "age": -0.8}

GOOD_TEXT = "Higher bmi increases the prediction, while higher age decreases it."


class StubClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        text = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return SimpleNamespace(text=text)


class FakePrototype:
    def __init__(self):
        self.distance_to_instance = 0.42
        self.feature_values = {"bmi": 0.25, "age": 0.55}
        self.target_value = 3.14


class TestSRExplanationInPrompt:
    def test_sr_explanation_appears_in_prompt(self):
        prompt = build_shap_explanation_prompt(
            SHAP, FEATURES, "Medical context.",
            sr_explanation="This model is predominantly linear in BMI.",
        )
        assert "predominantly linear" in prompt
        assert "mechanistic backbone" in prompt

    def test_prototypes_appear_in_prompt(self):
        proto = FakePrototype()
        prompt = build_shap_explanation_prompt(
            SHAP, FEATURES, "Medical context.",
            prototypes=[proto],
        )
        assert "Prototype 1" in prompt
        assert "0.420" in prompt or "0.42" in prompt   # distance

    def test_no_sr_explanation_omits_backbone_section(self):
        prompt = build_shap_explanation_prompt(SHAP, FEATURES, "ctx.")
        assert "mechanistic backbone" not in prompt

    def test_combined_sr_and_prototypes(self):
        proto = FakePrototype()
        prompt = build_shap_explanation_prompt(
            SHAP, FEATURES, "ctx.",
            sr_explanation="Linear trend in BMI.",
            prototypes=[proto],
        )
        assert "Linear trend" in prompt
        assert "Prototype 1" in prompt


class TestRegenerationLoopWithContext:
    def test_sr_explanation_threaded_to_prompt(self):
        explainer = StubClient([GOOD_TEXT])
        regeneration_loop(
            SHAP, FEATURES, "ctx.", explainer=explainer,
            sr_explanation="Linear BMI model.",
        )
        assert "Linear BMI model." in explainer.prompts[0]

    def test_prototypes_threaded_to_prompt(self):
        explainer = StubClient([GOOD_TEXT])
        proto = FakePrototype()
        regeneration_loop(
            SHAP, FEATURES, "ctx.", explainer=explainer,
            prototypes=[proto],
        )
        assert "Prototype 1" in explainer.prompts[0]

    def test_converged_result_has_ef_and_local_explanation(self):
        result = regeneration_loop(
            SHAP, FEATURES, "ctx.",
            explainer=StubClient([GOOD_TEXT]),
        )
        assert result.converged
        assert result.explanation == GOOD_TEXT
        assert result.ef is not None
        assert result.ef.composite > 0.7
