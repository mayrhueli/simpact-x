import pytest

from simpactx.fidelity.explanation_fidelity import (
    compute_explanation_fidelity,
    extract_feature_directions,
    find_mentions,
    top_k_features,
)

FEATURES = ["bmi", "age", "blood_pressure"]
SHAP = {"bmi": 2.0, "age": -1.0, "blood_pressure": 0.3}


def test_directions_are_read_from_the_words_after_the_feature():
    text = "Higher bmi increases the prediction substantially, while age decreases it slightly."
    assert extract_feature_directions(text, FEATURES) == {
        "bmi": "up", "age": "down", "blood_pressure": None,
    }


def test_underscore_in_a_feature_name_matches_a_space():
    text = "A rise in blood pressure increases the predicted value."
    assert extract_feature_directions(text, FEATURES)["blood_pressure"] == "up"


def test_negation_is_not_understood():
    # known limitation, stated in the paper
    text = "The value of bmi is not lower in this case."
    assert extract_feature_directions(text, FEATURES)["bmi"] == "down"


def test_perfect_explanation_scores_one():
    text = (
        "Higher bmi increases the prediction, higher age decreases it, "
        "and blood pressure slightly increases it."
    )
    ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=3)
    assert ef.direction_accuracy == 1.0
    assert ef.top_k_coverage == 1.0
    assert ef.rank_correlation == pytest.approx(1.0)
    assert ef.composite == pytest.approx(1.0)
    assert ef.wrong_direction_features == []
    assert ef.missing_top_k_features == []


def test_wrong_direction_is_reported():
    text = (
        "Higher bmi decreases the prediction, higher age decreases it, "
        "and blood pressure increases it."
    )
    ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=3)
    assert ef.direction_accuracy == pytest.approx(2 / 3)
    assert ef.wrong_direction_features == ["bmi"]


def test_missing_top_feature_is_reported():
    ef = compute_explanation_fidelity("Higher age decreases the prediction.", SHAP, FEATURES, k=2)
    assert ef.top_k_coverage == 0.5
    assert ef.missing_top_k_features == ["bmi"]


def test_reversed_mention_order_gives_negative_rank_correlation():
    text = (
        "First, blood pressure increases the result a little. "
        "Then age decreases it. Finally bmi increases it strongly."
    )
    ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=3)
    assert ef.rank_correlation == pytest.approx(-1.0)
    assert ef.composite == pytest.approx(2 / 3)


def test_empty_text():
    ef = compute_explanation_fidelity("", SHAP, FEATURES, k=3)
    assert (ef.direction_accuracy, ef.top_k_coverage, ef.rank_correlation) == (0.0, 0.0, 0.0)
    assert ef.composite == pytest.approx(1 / 6)


def test_helpers():
    assert top_k_features(SHAP, 2) == ["bmi", "age"]
    assert find_mentions("age first, then bmi.", FEATURES) == {"bmi": 16, "age": 0}