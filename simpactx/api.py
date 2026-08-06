"""simpactx REST API — local SHAP explanation via SIMPACT-X.

Endpoints
---------
GET  /health          liveness probe
POST /shap            compute global + local SHAP values
POST /prototypes      find k representative training prototypes
POST /explain         run the self-correcting SIMPACT-X regeneration loop
POST /ef              compute Explanation Fidelity for a given explanation text
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException

from simpactx.explanation.regeneration import regeneration_loop
from simpactx.fidelity.explanation_fidelity import EFResult
from simpactx.impact.prototypes import Prototype, find_prototypes
from simpactx.impact.shap_calculator import compute_shap
from simpactx.llm.client import OllamaClient
from simpactx.schemas import (
    EFRequest,
    EFResponse,
    LocalExplainRequest,
    LocalExplainResponse,
    PrototypeItem,
    PrototypesRequest,
    SHAPRequest,
    SHAPResponse,
)
from simpactx.sr_eval import evaluate_expression

app = FastAPI(
    title="simpactx — Local Explanation API",
    description="SHAP computation, prototype finding, and SIMPACT-X self-correcting explanation.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "simpactx"}


@app.post("/shap", response_model=SHAPResponse)
def shap_endpoint(body: SHAPRequest) -> SHAPResponse:
    """Compute global (mean |SHAP|) and local SHAP values for one instance."""
    X_train = np.array(body.X_train, dtype=float)
    X_test  = np.array(body.X_test,  dtype=float)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        return evaluate_expression(body.expression_str, X, body.feature_names)

    try:
        result = compute_shap(
            predict_fn=predict_fn,
            X_train=X_train,
            X_test=X_test,
            instance_idx=body.instance_idx,
            feature_names=body.feature_names,
            max_background=body.max_background,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SHAPResponse(
        global_importance=result.global_importance,
        local_values=result.local_values,
    )


@app.post("/prototypes", response_model=list[PrototypeItem])
def prototypes_endpoint(body: PrototypesRequest) -> list[PrototypeItem]:
    """Find k representative prototypes from the training set."""
    X_train  = np.array(body.X_train, dtype=float)
    y_train  = np.array(body.y_train, dtype=float)
    instance = np.array(body.instance, dtype=float)

    try:
        protos: list[Prototype] = find_prototypes(
            X_train=X_train,
            y_train=y_train,
            instance=instance,
            feature_names=body.feature_names,
            k=body.k,
            shap_importances=body.shap_local,
            top_k_shap=body.top_k_shap,
            groups=body.groups,
            instance_group=body.instance_group,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return [
        PrototypeItem(
            index=p.index,
            feature_values=p.feature_values,
            target_value=p.target_value,
            distance_to_instance=p.distance_to_instance,
        )
        for p in protos
    ]


@app.post("/explain", response_model=LocalExplainResponse)
def explain_endpoint(body: LocalExplainRequest) -> LocalExplainResponse:
    """Run the SIMPACT-X self-correcting local explanation loop."""
    explainer = OllamaClient("local")

    prototypes: list[Prototype] = [
        Prototype(
            index=p.index,
            feature_values=p.feature_values,
            target_value=p.target_value,
            distance_to_instance=p.distance_to_instance,
        )
        for p in body.prototypes
    ]

    try:
        result = regeneration_loop(
            shap_local=body.shap_local,
            feature_names=body.feature_names,
            domain_context=body.domain_context,
            explainer=explainer,
            instance_values=body.instance_values or None,
            predicted_value=body.predicted_value,
            use_validator=body.use_validator,
            max_rounds=body.max_rounds,
            top_k=body.top_k,
            sr_explanation=body.sr_explanation,
            prototypes=prototypes if prototypes else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return LocalExplainResponse(
        explanation=result.explanation,
        ef=_ef_response(result.ef),
        rounds_used=result.rounds_used,
        converged=result.converged,
        latency_s=result.latency_s,
    )


@app.post("/ef", response_model=EFResponse)
def ef_endpoint(body: EFRequest) -> EFResponse:
    """Compute Explanation Fidelity for an existing explanation text.

    Used by veritas ablation study for post-hoc EF scoring (NO_VALIDATOR
    condition where EF is not used as a gate but still reported).
    """
    from simpactx.fidelity.explanation_fidelity import compute_explanation_fidelity

    try:
        ef = compute_explanation_fidelity(
            text=body.explanation,
            shap_local=body.shap_local,
            feature_names=body.feature_names,
            k=body.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _ef_response(ef)  # type: ignore[return-value]


def _ef_response(ef: EFResult | None) -> EFResponse | None:
    if ef is None:
        return None
    return EFResponse(
        direction_accuracy=ef.direction_accuracy,
        top_k_coverage=ef.top_k_coverage,
        rank_correlation=ef.rank_correlation,
        composite=ef.composite,
        k=ef.k,
        wrong_direction_features=ef.wrong_direction_features,
        missing_top_k_features=ef.missing_top_k_features,
    )