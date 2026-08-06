"""Tests for find_prototypes: group exclusion and SHAP-feature restriction."""
from __future__ import annotations

import numpy as np
import pytest

from simpactx.impact.prototypes import find_prototypes


def _make_data(n: int = 60, n_features: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, n_features))
    y = rng.random(n)
    return X, y


# ── group exclusion ───────────────────────────────────────────────────────────────

class TestGroupExclusion:
    def test_no_prototype_shares_group_with_query(self):
        """Every returned prototype must come from a different group than the query."""
        rng = np.random.default_rng(7)
        n_sows = 10
        rows_per_sow = 6
        n = n_sows * rows_per_sow

        X = rng.random((n, 4))
        y = rng.random(n)
        groups = np.repeat(np.arange(n_sows), rows_per_sow).tolist()

        query_group = 3
        instance = X[query_group * rows_per_sow]  # any row from sow 3

        protos = find_prototypes(
            X_train=X,
            y_train=y,
            instance=instance,
            feature_names=["a", "b", "c", "d"],
            k=5,
            groups=groups,
            instance_group=query_group,
        )

        assert len(protos) > 0, "Expected at least one prototype"
        for p in protos:
            proto_group = groups[p.index]
            assert proto_group != query_group, (
                f"Prototype at index {p.index} shares group {proto_group} with query"
            )

    def test_no_exclusion_when_group_params_absent(self):
        """Without group params, prototypes can come from any training row."""
        X, y = _make_data(n=30)
        instance = X[0]
        protos = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=[f"f{i}" for i in range(6)], k=3,
        )
        assert len(protos) == 3

    def test_empty_result_when_all_same_group(self):
        """When the entire training set shares the query's group, return empty list."""
        X, y = _make_data(n=20)
        instance = X[0]
        groups = [42] * 20  # all same group
        protos = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=[f"f{i}" for i in range(6)], k=3,
            groups=groups, instance_group=42,
        )
        assert protos == []

    def test_target_value_from_y_train(self):
        """Each prototype's target_value must equal y_train at its row index."""
        rng = np.random.default_rng(1)
        X = rng.random((40, 3))
        y = rng.random(40) * 300  # simulate minutes
        instance = X[5]

        protos = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=["x0", "x1", "x2"], k=3,
        )
        for p in protos:
            assert p.target_value == pytest.approx(float(y[p.index])), (
                f"target_value mismatch at index {p.index}"
            )


# ── SHAP-feature restriction ──────────────────────────────────────────────────────────────

class TestSHAPRestriction:
    def _fixture_with_dominant_static_feature(self):
        """
        Construct X where feature 'static' has a huge spread (dominates L2) but
        zero SHAP importance, while features 'shap_a', 'shap_b' have small spread
        but high SHAP importance.

        Without SHAP restriction, KMeans clusters on 'static', making nearest
        prototypes all the ones with similar 'static' values.
        With SHAP restriction, clustering ignores 'static' and picks diverse
        prototypes in the (shap_a, shap_b) subspace.
        """
        rng = np.random.default_rng(42)
        n = 60
        # 'static' feature: takes only two values (0 or 100) per block of 30
        static = np.array([0.0] * 30 + [100.0] * 30)
        shap_a = rng.random(n)
        shap_b = rng.random(n)

        X = np.column_stack([static, shap_a, shap_b])
        y = rng.random(n) * 100
        feature_names = ["static", "shap_a", "shap_b"]

        # Query instance is in the first block (static=0)
        instance = np.array([0.0, 0.5, 0.5])

        shap_importances = {"static": 0.001, "shap_a": 0.8, "shap_b": 0.7}
        return X, y, instance, feature_names, shap_importances

    def test_shap_restriction_changes_selection(self):
        """Prototypes selected with and without SHAP restriction should differ."""
        X, y, instance, feature_names, shap_imp = self._fixture_with_dominant_static_feature()

        protos_all = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=feature_names, k=3, random_state=0,
        )
        protos_shap = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=feature_names, k=3, random_state=0,
            shap_importances=shap_imp, top_k_shap=2,
        )

        idx_all = {p.index for p in protos_all}
        idx_shap = {p.index for p in protos_shap}
        assert idx_all != idx_shap, (
            "SHAP-restricted prototypes should differ from all-feature prototypes "
            "when a dominant static feature is present"
        )

    def test_shap_restricted_prototypes_avoid_dominant_feature_leakage(self):
        """With SHAP restriction, prototypes should NOT be exclusively from one static block."""
        X, y, instance, feature_names, shap_imp = self._fixture_with_dominant_static_feature()

        protos_shap = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=feature_names, k=3, random_state=0,
            shap_importances=shap_imp, top_k_shap=2,
        )

        # With all-feature KMeans, 'static' dominates: all protos come from the
        # same block (static=0, indices 0-29). With SHAP restriction, at least
        # one prototype should come from the other block (indices 30-59).
        assert any(p.index >= 30 for p in protos_shap), (
            "SHAP restriction should allow prototypes from both static blocks"
        )

    def test_top_k_shap_limits_feature_columns(self):
        """top_k_shap=1 uses only the single most important feature."""
        rng = np.random.default_rng(5)
        X = rng.random((30, 4))
        y = rng.random(30)
        instance = X[0]
        shap_imp = {"f0": 0.9, "f1": 0.1, "f2": 0.05, "f3": 0.01}

        # Should run without error; result is just a subset with 1 feature for KMeans.
        protos = find_prototypes(
            X_train=X, y_train=y, instance=instance,
            feature_names=["f0", "f1", "f2", "f3"], k=3,
            shap_importances=shap_imp, top_k_shap=1,
        )
        assert len(protos) == 3