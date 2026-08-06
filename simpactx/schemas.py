"""Pydantic request/response schemas for the simpactx REST API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


# ── SHAP ───────────────────────────────────────────────────────────────────────────────

class SHAPRequest(BaseModel):
    expression_str: str            # SR expression evaluated as predict_fn
    feature_names: list[str]
    X_train: list[list[float]]
    X_test: list[list[float]]
    instance_idx: int
    max_background: int = 100


class SHAPResponse(BaseModel):
    global_importance: dict[str, float]
    local_values: dict[str, float]


# ── Prototypes ───────────────────────────────────────────────────────────────────────────

class PrototypesRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    instance: list[float]
    feature_names: list[str]
    k: int = 3
    shap_local: Optional[dict[str, float]] = None
    top_k_shap: int = 8
    groups: Optional[list] = None
    instance_group: Optional[str] = None


class PrototypeItem(BaseModel):
    index: int
    feature_values: dict[str, float]
    target_value: float
    distance_to_instance: float


# ── Local explanation (regeneration loop) ─────────────────────────────────────────────

class LocalExplainRequest(BaseModel):
    shap_local: dict[str, float]
    feature_names: list[str]
    domain_context: str
    instance_values: dict[str, float] = {}
    predicted_value: Optional[float] = None
    sr_explanation: Optional[str] = None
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
    ef: Optional[EFResponse]
    rounds_used: int
    converged: bool
    latency_s: float