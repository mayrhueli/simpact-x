from __future__ import annotations

from dataclasses import asdict

import numpy as np
from fastapi import FastAPI, HTTPException

from simpactx.explanation.regeneration import regeneration_loop
from simpactx.fidelity.explanation_fidelity import compute_explanation_fidelity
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

app = FastAPI(title="simpactx", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "simpactx"}


@app.post("/shap", response_model=SHAPResponse)
def shap(body: SHAPRequest) -> SHAPResponse:
    def predict_fn(X: np.ndarray) -> np.ndarray:
        return evaluate_expression(body.expression_str, X, body.feature_names)

    try:
        result = compute_shap(
            predict_fn=predict_fn,
            X_train=np.array(body.X_train, dtype=float),
            X_test=np.array(body.X_test, dtype=float),
            instance_idx=body.instance_idx,
            feature_names=body.feature_names,
            max_background=body.max_background,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SHAPResponse(
        global_importance=result.global_importance, local_values=result.local_values
    )


@app.post("/prototypes", response_model=list[PrototypeItem])
def prototypes(body: PrototypesRequest) -> list[PrototypeItem]:
    try:
        found = find_prototypes(
            X_train=np.array(body.X_train, dtype=float),
            y_train=np.array(body.y_train, dtype=float),
            instance=np.array(body.instance, dtype=float),
            feature_names=body.feature_names,
            k=body.k,
            shap_importances=body.shap_local,
            top_k_shap=body.top_k_shap,
            groups=body.groups,
            instance_group=body.instance_group,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return [PrototypeItem(**asdict(p)) for p in found]


@app.post("/explain", response_model=LocalExplainResponse)
def explain(body: LocalExplainRequest) -> LocalExplainResponse:
    try:
        result = regeneration_loop(
            shap_local=body.shap_local,
            feature_names=body.feature_names,
            domain_context=body.domain_context,
            explainer=OllamaClient(),
            instance_values=body.instance_values or None,
            predicted_value=body.predicted_value,
            use_validator=body.use_validator,
            max_rounds=body.max_rounds,
            top_k=body.top_k,
            sr_explanation=body.sr_explanation,
            prototypes=[Prototype(**p.model_dump()) for p in body.prototypes] or None,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return LocalExplainResponse(
        explanation=result.explanation,
        ef=EFResponse(**asdict(result.ef)) if result.ef else None,
        rounds_used=result.rounds_used,
        converged=result.converged,
        latency_s=result.latency_s,
    )


@app.post("/ef", response_model=EFResponse)
def ef(body: EFRequest) -> EFResponse:
    """Score an existing explanation text without running the loop."""
    try:
        result = compute_explanation_fidelity(
            text=body.explanation,
            shap_local=body.shap_local,
            feature_names=body.feature_names,
            k=body.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return EFResponse(**asdict(result))