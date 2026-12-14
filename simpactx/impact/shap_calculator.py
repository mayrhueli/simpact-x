from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shap


@dataclass
class SHAPResult:
    global_importance: dict[str, float]
    local_values: dict[str, float]


def compute_shap(
    predict_fn,
    X_train: np.ndarray,
    X_test: np.ndarray,
    instance_idx: int,
    feature_names: list[str],
    max_background: int = 100,
) -> SHAPResult:
    """KernelSHAP values for X_test[instance_idx] (local) and mean |SHAP|
    over the first 200 test rows (global). Background: a sample of X_train."""
    background = shap.sample(X_train, min(max_background, len(X_train)))
    explainer = shap.KernelExplainer(predict_fn, background)

    local_shap = explainer.shap_values(X_test[[instance_idx]], silent=True)
    if isinstance(local_shap, list):
        local_shap = local_shap[0]
    local_shap = np.asarray(local_shap).flatten()

    global_shap = explainer.shap_values(X_test[: min(200, len(X_test))], silent=True)
    if isinstance(global_shap, list):
        global_shap = global_shap[0]
    global_importance = np.mean(np.abs(global_shap), axis=0)

    names = feature_names
    return SHAPResult(
        global_importance={n: float(v) for n, v in zip(names, global_importance, strict=True)},
        local_values={n: float(v) for n, v in zip(names, local_shap, strict=True)},
    )