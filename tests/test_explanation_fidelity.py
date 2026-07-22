"""Tests for Explanation Fidelity (EF): direction extraction, coverage,
rank correlation, composite (paper Table 3 + limitation L1)."""
import pytest

from simpactx.fidelity.explanation_fidelity import (
    compute_explanation_fidelity,
    extract_feature_directions,
    find_mentions,
    top_k_features,
)

FEATURES = ["bmi", "age", "blood_pressure"]
SHAP = {"bmi": 2.0, "age": -1.0, "blood_pressure": 0.3}


class TestDirectionExtraction:
    def test_clear_directions(self):
        text = ("Higher bmi increases the prediction substantially, "
                "while age decreases it slightly.")
        d = extract_feature_directions(text, FEATURES)
        assert d["bmi"] == "up"
        assert d["age"] == "down"
        assert d["blood_pressure"] is None

    def test_underscore_feature_matches_space_variant(self):
        text = "A rise in blood pressure increases the predicted value."
        d = extract_feature_directions(text, FEATURES)
        assert d["blood_pressure"] == "up"

    def test_unmentioned_feature_is_none(self):
        d = extract_feature_directions("Nothing relevant here.", FEATURES)
        assert all(v is None for v in d.values())

    def test_negation_limitation_L1(self):
        # Documented limitation: "not lower" is read as down (wrong).
        # If this test starts failing, limitation L1 has been fixed —
        # update the paper's limitation section accordingly.
        text = "The value of bmi is not lower in this case."
        d = extract_feature_directions(text, FEATURES)
        assert d["bmi"] == "down"


class TestCompositeEF:
    def test_perfect_explanation_scores_one(self):
        text = ("Higher bmi increases the prediction, higher age decreases it, "
                "and blood pressure slightly increases it.")
        ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=3)
        assert ef.direction_accuracy == pytest.approx(1.0)
        assert ef.top_k_coverage == pytest.approx(1.0)
        assert ef.rank_correlation == pytest.approx(1.0)
        assert ef.composite == pytest.approx(1.0)
        assert ef.wrong_direction_features == []
        assert ef.missing_top_k_features == []

    def test_wrong_direction_is_detected(self):
        text = ("Higher bmi decreases the prediction, higher age decreases it, "
                "and blood pressure increases it.")
        ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=3)
        assert ef.direction_accuracy == pytest.approx(2 / 3)
        assert ef.wrong_direction_features == ["bmi"]

    def test_missing_top_feature_reduces_coverage(self):
        text = "Higher age decreases the prediction."
        ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=2)
        assert ef.top_k_coverage == pytest.approx(0.5)
        assert "bmi" in ef.missing_top_k_features

    def test_reverse_mention_order_gives_negative_rank_correlation(self):
        text = ("First, blood pressure increases the result a little. "
                "Then age decreases it. Finally bmi increases it strongly.")
        ef = compute_explanation_fidelity(text, SHAP, FEATURES, k=3)
        assert ef.rank_correlation < 0

    def test_empty_text_scores_zero_directions_and_coverage(self):
        ef = compute_explanation_fidelity("", SHAP, FEATURES, k=3)
        assert ef.direction_accuracy == 0.0
        assert ef.top_k_coverage == 0.0
        assert ef.composite < 0.5


class TestHelpers:
    def test_top_k_features_ranked_by_abs_value(self):
        assert top_k_features(SHAP, 2) == ["bmi", "age"]

    def test_find_mentions_returns_first_positions_in_order(self):
        text = "age first, then bmi."
        mentions = find_mentions(text, FEATURES)
        assert mentions["age"] < mentions["bmi"]
        assert "blood_pressure" not in mentions
