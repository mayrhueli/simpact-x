"""Tests for Model Fidelity (MF) sub-scores and composite (paper Table 2)."""
import numpy as np
import pytest

from simpactx.fidelity.model_fidelity import (
    compute_model_fidelity,
    importance_rank_correlation,
    pdp_curve,
    pdp_monotonicity,
    permutation_importances,
)

RNG = np.random.default_rng(42)
FEATURES = ["a", "b", "c", "d"]


def _linear_data(n=500):
    X = RNG.uniform(-1, 1, (n, 4))
    # y = 3a + 2b - 1c + 0d  — clean linear ground truth
    y = 3 * X[:, 0] + 2 * X[:, 1] - 1 * X[:, 2]
    return X, y


def _linear_predict(X):
    return 3 * X[:, 0] + 2 * X[:, 1] - 1 * X[:, 2]


class TestPDP:
    def test_pdp_linear_feature_is_monotone(self):
        X, _ = _linear_data()
        _, pdp = pdp_curve(_linear_predict, X, feature_idx=0)
        assert pdp_monotonicity(pdp) == 1.0

    def test_pdp_inactive_feature_is_flat_and_trivially_monotone(self):
        X, _ = _linear_data()
        _, pdp = pdp_curve(_linear_predict, X, feature_idx=3)
        assert np.allclose(pdp, pdp[0])
        assert pdp_monotonicity(pdp) == 1.0

    def test_sine_pdp_is_not_monotone(self):
        X = RNG.uniform(0, 4 * np.pi, (500, 1))
        _, pdp = pdp_curve(lambda X: np.sin(X[:, 0]), X, feature_idx=0)
        assert pdp_monotonicity(pdp) < 0.7


class TestPermutationImportance:
    def test_importance_ordering_matches_coefficients(self):
        X, y = _linear_data()
        imp = permutation_importances(_linear_predict, X, y, FEATURES, seed=0)
        assert imp["a"] > imp["b"] > imp["c"] > imp["d"]
        assert imp["d"] == pytest.approx(0.0, abs=1e-9)


class TestRankCorrelation:
    def test_identical_rankings_give_one(self):
        imp = {"a": 3.0, "b": 2.0, "c": 1.0}
        assert importance_rank_correlation(imp, dict(imp)) == pytest.approx(1.0)

    def test_reversed_rankings_give_minus_one(self):
        a = {"a": 3.0, "b": 2.0, "c": 1.0}
        b = {"a": 1.0, "b": 2.0, "c": 3.0}
        assert importance_rank_correlation(a, b) == pytest.approx(-1.0)

    def test_fewer_than_three_common_features_returns_zero(self):
        assert importance_rank_correlation({"a": 1.0}, {"a": 1.0}) == 0.0


class TestCompositeMF:
    def test_faithful_linear_model_scores_high(self):
        X, y = _linear_data()
        shap_global = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}
        mf = compute_model_fidelity(_linear_predict, X, y, FEATURES, shap_global)
        assert mf.composite > 0.85
        assert mf.monotonicity == pytest.approx(1.0)
        assert mf.rho_rank > 0.9

    def test_spurious_shap_lowers_rho_rank_compas_failure_mode(self):
        # Model importance order a > b > c, but SHAP claims the reverse —
        # the divergence the paper uses to ground the MF-prerequisite claim.
        X, y = _linear_data()
        spurious_shap = {"a": 0.1, "b": 0.5, "c": 2.0, "d": 3.0}
        mf = compute_model_fidelity(_linear_predict, X, y, FEATURES, spurious_shap)
        assert mf.rho_rank < 0.3

    def test_composite_is_in_unit_interval(self):
        X, y = _linear_data()
        shap_global = {f: 1.0 for f in FEATURES}
        mf = compute_model_fidelity(_linear_predict, X, y, FEATURES, shap_global)
        assert 0.0 <= mf.composite <= 1.0
