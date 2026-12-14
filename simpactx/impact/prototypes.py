from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


@dataclass
class Prototype:
    index: int
    feature_values: dict[str, float]
    target_value: float
    distance_to_instance: float


def find_prototypes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    instance: np.ndarray,
    feature_names: list[str],
    k: int = 3,
    random_state: int = 42,
    shap_importances: dict[str, float] | None = None,
    top_k_shap: int = 8,
    groups: list | None = None,
    instance_group=None,
) -> list[Prototype]:
    """k training rows that represent the data, sorted by distance to instance.

    KMeans on standardised features; each centroid is replaced by its nearest
    training row. With shap_importances, only the top_k_shap features by |SHAP|
    enter the distance, so irrelevant features do not dominate it. With groups
    and instance_group, rows of the instance's own group (e.g. the same sow)
    are not candidates.
    """
    if groups is not None and instance_group is not None:
        candidate_mask = np.asarray(groups) != instance_group
    else:
        candidate_mask = np.ones(len(X_train), dtype=bool)

    X_cand = X_train[candidate_mask]
    y_cand = y_train[candidate_mask]
    cand_indices = np.where(candidate_mask)[0]

    if len(X_cand) == 0:
        return []

    if shap_importances:
        ranked = sorted(shap_importances, key=lambda f: abs(shap_importances[f]), reverse=True)
        selected = ranked[:top_k_shap]
        col_idx = [j for j, n in enumerate(feature_names) if n in selected]
    else:
        col_idx = list(range(len(feature_names)))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cand[:, col_idx])
    instance_scaled = scaler.transform(instance[col_idx].reshape(1, -1))[0]

    km = KMeans(n_clusters=min(k, len(X_scaled)), random_state=random_state, n_init="auto")
    km.fit(X_scaled)

    prototypes = []
    seen = set()
    for center in km.cluster_centers_:
        order = np.argsort(np.linalg.norm(X_scaled - center, axis=1))
        local_idx = next((i for i in order if i not in seen), int(order[0]))
        seen.add(local_idx)

        orig_idx = int(cand_indices[local_idx])
        prototypes.append(
            Prototype(
                index=orig_idx,
                feature_values={
                    name: float(X_train[orig_idx, j]) for j, name in enumerate(feature_names)
                },
                target_value=float(y_cand[local_idx]),
                distance_to_instance=float(np.linalg.norm(X_scaled[local_idx] - instance_scaled)),
            )
        )

    prototypes.sort(key=lambda p: p.distance_to_instance)
    return prototypes