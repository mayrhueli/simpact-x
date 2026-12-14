from fake_llm import FakeLLM

from simpactx.explanation.regeneration import build_shap_explanation_prompt, regeneration_loop
from simpactx.impact.prototypes import Prototype

FEATURES = ["bmi", "age"]
SHAP = {"bmi": 1.0, "age": -0.5}
GOOD = "Higher bmi increases the prediction, while higher age decreases it."
WRONG = "Higher bmi decreases the prediction."
OFF_TOPIC = "The weather was nice that day."


def test_good_first_answer_is_accepted():
    result = regeneration_loop(SHAP, FEATURES, "ctx", FakeLLM([GOOD]))
    assert result.converged
    assert result.rounds_used == 1
    assert result.explanation == GOOD
    assert result.ef.composite == 1.0


def test_feedback_names_the_errors():
    llm = FakeLLM([WRONG, GOOD])
    result = regeneration_loop(SHAP, FEATURES, "ctx", llm)
    assert result.rounds_used == 2
    assert llm.prompts[1].startswith(llm.prompts[0])
    assert f"Your previous attempt:\n{WRONG}" in llm.prompts[1]
    assert "direction for 'bmi' is wrong: it actually increases" in llm.prompts[1]
    assert "feature 'age' is not mentioned at all" in llm.prompts[1]


def test_best_round_is_returned_when_none_passes():
    result = regeneration_loop(SHAP, FEATURES, "ctx", FakeLLM([OFF_TOPIC, WRONG, OFF_TOPIC]))
    assert not result.converged
    assert result.rounds_used == 3
    assert result.explanation == WRONG


def test_single_pass():
    result = regeneration_loop(SHAP, FEATURES, "ctx", FakeLLM([OFF_TOPIC]), max_rounds=1)
    assert not result.converged
    assert result.rounds_used == 1


def test_without_validator_the_first_answer_is_returned_unchecked():
    result = regeneration_loop(SHAP, FEATURES, "ctx", FakeLLM([OFF_TOPIC]), use_validator=False)
    assert result.converged
    assert result.ef is None


def test_prompt_content():
    proto = Prototype(7, {"bmi": 0.25, "age": 0.55}, 3.14, 0.42)
    prompt = build_shap_explanation_prompt(
        SHAP, " Medical data. ", {"bmi": 0.3}, 151.5, sr_explanation="Linear in bmi.",
        prototypes=[proto],
    )
    assert prompt.startswith("Domain context:\nMedical data.\n")
    assert "Instance being explained:\n  bmi=0.300\n" in prompt
    assert "Predicted value: 151.5000\n" in prompt
    assert "Linear in bmi.\n(Use this as the mechanistic backbone" in prompt
    assert "  - bmi: SHAP=+1.0000 (pushes the prediction up)\n" in prompt
    assert "  - age: SHAP=-0.5000 (pushes the prediction down)\n" in prompt
    assert "  Example 1 (distance 0.42): bmi=0.25, age=0.55, outcome 3.1\n" in prompt
    assert "- Mention all 2 most important features by name.\n" in prompt

    plain = build_shap_explanation_prompt(SHAP, "ctx")
    assert "backbone" not in plain
    assert "Similar training examples" not in plain
    assert "prototype" not in plain