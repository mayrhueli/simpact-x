from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shap


@dataclass
class SHAPResult:
    global_importance: dict[str, float]
    local_values: dict[str, float]
    feature_names: list[str]
    instance_index: int

    def top_features(self, k: int = 3) -> list[tuple[str, float]]:
        """Return the k features with largest |local SHAP value|, sorted descending."""
        ranked = sorted(
            self.local_values.items(), key=lambda kv: abs(kv[1]), reverse=True
        )
        return ranked[:k]


def compute_shap(
    predict_fn,
    X_train: np.ndarray,
    X_test: np.ndarray,
    instance_idx: int,
    feature_names: list[str],
    max_background: int = 100,
) -> SHAPResult:
    """
    Compute global (mean |SHAP|) and local SHAP values for a single instance.

    predict_fn: callable (np.ndarray) -> np.ndarray — the model's predict method.
    X_train: background dataset for the SHAP explainer.
    X_test: dataset from which the target instance is drawn.
    instance_idx: row index into X_test.
    """
    n_background = min(max_background, len(X_train))
    background = shap.sample(X_train, n_background)

    explainer = shap.KernelExplainer(predict_fn, background)

    instance = X_test[[instance_idx]]
    local_shap = explainer.shap_values(instance, silent=True)

    if isinstance(local_shap, list):
        local_shap = local_shap[0]
    local_shap = np.asarray(local_shap).flatten()

    # Global: average absolute SHAP over full X_test (or a sample of it).
    n_global = min(200, len(X_test))
    global_shap_raw = explainer.shap_values(X_test[:n_global], silent=True)
    if isinstance(global_shap_raw, list):
        global_shap_raw = global_shap_raw[0]
    global_importance_arr = np.mean(np.abs(global_shap_raw), axis=0)

    global_importance = {
        name: float(v) for name, v in zip(feature_names, global_importance_arr)
    }
    local_values = {
        name: float(v) for name, v in zip(feature_names, local_shap)
    }

    return SHAPResult(
        global_importance=global_importance,
        local_values=local_values,
        feature_names=feature_names,
        instance_index=instance_idx,
    )
