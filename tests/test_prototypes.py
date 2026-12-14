import numpy as np

from simpactx.impact.prototypes import find_prototypes

RNG = np.random.default_rng(0)
X = RNG.random((60, 4))
Y = RNG.random(60) * 100
NAMES = ["a", "b", "c", "d"]


def test_prototypes_are_training_rows_sorted_by_distance():
    protos = find_prototypes(X, Y, X[5], NAMES, k=3)
    assert len(protos) == 3
    assert len({p.index for p in protos}) == 3
    distances = [p.distance_to_instance for p in protos]
    assert distances == sorted(distances)
    for p in protos:
        assert p.target_value == Y[p.index]
        assert list(p.feature_values.values()) == X[p.index].tolist()


def test_same_seed_gives_same_prototypes():
    assert find_prototypes(X, Y, X[5], NAMES) == find_prototypes(X, Y, X[5], NAMES)


def test_rows_of_the_instance_group_are_excluded():
    groups = np.repeat(np.arange(10), 6).tolist()
    protos = find_prototypes(X, Y, X[18], NAMES, k=5, groups=groups, instance_group=3)
    assert len(protos) == 5
    assert all(groups[p.index] != 3 for p in protos)
    assert find_prototypes(X, Y, X[0], NAMES, groups=[7] * 60, instance_group=7) == []


def test_shap_importances_restrict_the_distance_to_the_top_features():
    # "static" has a huge spread but no importance: without the restriction it
    # decides the clusters, with it prototypes come from both static blocks.
    static = np.array([0.0] * 30 + [100.0] * 30)
    X = np.column_stack([static, RNG.random(60), RNG.random(60)])
    names = ["static", "u", "v"]
    instance = np.array([0.0, 0.5, 0.5])
    importances = {"static": 0.001, "u": 0.8, "v": 0.7}

    plain = find_prototypes(X, Y, instance, names, k=3, random_state=0)
    restricted = find_prototypes(
        X, Y, instance, names, k=3, random_state=0, shap_importances=importances, top_k_shap=2
    )
    assert {p.index for p in plain} != {p.index for p in restricted}
    assert any(p.index >= 30 for p in restricted)


def test_k_is_capped_by_the_number_of_rows():
    assert len(find_prototypes(X[:2], Y[:2], X[5], NAMES, k=3)) == 2