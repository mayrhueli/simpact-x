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
) -> list[Prototype]:
    """
    Find k representative prototypes from the training set using KMeans.
    Each cluster centroid is replaced by the nearest actual training point.
    Returns prototypes sorted by distance to the query instance.

    instance: 1-D array of shape (n_features,).
    """
    n_clusters = min(k, len(X_train))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    instance_scaled = scaler.transform(instance.reshape(1, -1))[0]

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    km.fit(X_scaled)

    prototypes: list[Prototype] = []
    seen: set[int] = set()

    for center in km.cluster_centers_:
        dists = np.linalg.norm(X_scaled - center, axis=1)
        # Pick nearest training point to centroid that hasn't been used yet.
        order = np.argsort(dists)
        idx = next((i for i in order if i not in seen), int(order[0]))
        seen.add(idx)

        dist_to_instance = float(np.linalg.norm(X_scaled[idx] - instance_scaled))
        prototypes.append(
            Prototype(
                index=int(idx),
                feature_values={
                    name: float(X_train[idx, j])
                    for j, name in enumerate(feature_names)
                },
                target_value=float(y_train[idx]),
                distance_to_instance=dist_to_instance,
            )
        )

    prototypes.sort(key=lambda p: p.distance_to_instance)
    return prototypes
