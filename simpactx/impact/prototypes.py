from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    groups: list[Any] | None = None,
    instance_group: Any = None,
) -> list[Prototype]:
    """
    Find k representative prototypes from the training set using KMeans.
    Each cluster centroid is replaced by the nearest actual training point.
    Returns prototypes sorted by distance to the query instance.

    instance: 1-D array of shape (n_features,).

    shap_importances: if provided, KMeans runs only on the top-`top_k_shap`
        features by |SHAP| importance, preventing static irrelevant features
        from dominating the distance metric.

    groups / instance_group: if provided, any training row whose group label
        equals `instance_group` is excluded from candidate selection, preventing
        data leakage when group membership (e.g. sow ID) is known at query time.
    """
    # Build a mask for allowed candidate rows (exclude same-group rows).
    if groups is not None and instance_group is not None:
        groups_arr = np.asarray(groups)
        candidate_mask = groups_arr != instance_group
    else:
        candidate_mask = np.ones(len(X_train), dtype=bool)

    X_cand = X_train[candidate_mask]
    y_cand = y_train[candidate_mask]
    cand_indices = np.where(candidate_mask)[0]  # maps back to original indices

    if len(X_cand) == 0:
        return []

    # Restrict feature columns to top-k SHAP features when importances provided.
    if shap_importances:
        ranked_feats = sorted(shap_importances, key=lambda f: abs(shap_importances[f]), reverse=True)
        selected_feats = ranked_feats[:top_k_shap]
        col_idx = [j for j, n in enumerate(feature_names) if n in selected_feats]
    else:
        col_idx = list(range(len(feature_names)))

    X_sub = X_cand[:, col_idx]
    inst_sub = instance[col_idx]

    n_clusters = min(k, len(X_sub))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)
    instance_scaled = scaler.transform(inst_sub.reshape(1, -1))[0]

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    km.fit(X_scaled)

    prototypes: list[Prototype] = []
    seen: set[int] = set()

    for center in km.cluster_centers_:
        dists = np.linalg.norm(X_scaled - center, axis=1)
        # Pick nearest training point to centroid that hasn't been used yet.
        order = np.argsort(dists)
        local_idx = next((i for i in order if i not in seen), int(order[0]))
        seen.add(local_idx)

        orig_idx = int(cand_indices[local_idx])
        dist_to_instance = float(np.linalg.norm(X_scaled[local_idx] - instance_scaled))
        prototypes.append(
            Prototype(
                index=orig_idx,
                feature_values={
                    name: float(X_train[orig_idx, j])
                    for j, name in enumerate(feature_names)
                },
                target_value=float(y_cand[local_idx]),
                distance_to_instance=dist_to_instance,
            )
        )

    prototypes.sort(key=lambda p: p.distance_to_instance)
    return prototypes