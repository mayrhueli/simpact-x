from __future__ import annotations

from pydantic import BaseModel


class SHAPRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    X_train: list[list[float]]
    X_test: list[list[float]]
    instance_idx: int
    max_background: int = 100


class SHAPResponse(BaseModel):
    global_importance: dict[str, float]
    local_values: dict[str, float]


class PrototypesRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    instance: list[float]
    feature_names: list[str]
    k: int = 3
    shap_local: dict[str, float] | None = None
    top_k_shap: int = 8
    groups: list | None = None
    instance_group: str | None = None


class PrototypeItem(BaseModel):
    index: int
    feature_values: dict[str, float]
    target_value: float
    distance_to_instance: float


class LocalExplainRequest(BaseModel):
    shap_local: dict[str, float]
    feature_names: list[str]
    domain_context: str
    instance_values: dict[str, float] = {}
    predicted_value: float | None = None
    sr_explanation: str | None = None
    prototypes: list[PrototypeItem] = []
    use_validator: bool = True
    max_rounds: int = 3
    top_k: int = 3


class EFRequest(BaseModel):
    explanation: str
    shap_local: dict[str, float]
    feature_names: list[str]
    top_k: int = 3


class EFResponse(BaseModel):
    direction_accuracy: float
    top_k_coverage: float
    rank_correlation: float
    composite: float
    k: int
    wrong_direction_features: list[str]
    missing_top_k_features: list[str]


class LocalExplainResponse(BaseModel):
    explanation: str
    ef: EFResponse | None
    rounds_used: int
    converged: bool
    latency_s: float