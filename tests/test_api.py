import numpy as np
from fake_llm import FakeLLM
from fastapi.testclient import TestClient

import simpactx.api

client = TestClient(simpactx.api.app)

X = np.random.default_rng(42).uniform(0, 1, (30, 2))
NAMES = ["a", "b"]


def test_health():
    assert client.get("/health").json() == {"status": "ok", "service": "simpactx"}


def test_incomplete_payload_is_rejected():
    assert client.post("/shap", json={"X_train": [[1, 2]]}).status_code == 422
    assert client.post("/explain", json={"shap_local": {"a": 0.1}}).status_code == 422


def test_shap_of_a_linear_expression():
    body = {
        "expression_str": "2*a - x1", "feature_names": NAMES,
        "X_train": X[:20].tolist(), "X_test": X[20:].tolist(), "instance_idx": 0,
    }
    data = client.post("/shap", json=body).json()
    # for a linear model SHAP is coefficient * (x - background mean)
    expected = [2, -1] * (X[20] - X[:20].mean(axis=0))
    assert np.allclose(list(data["local_values"].values()), expected)
    assert list(data["global_importance"]) == NAMES


def test_prototypes():
    body = {
        "X_train": X.tolist(), "y_train": X.sum(axis=1).tolist(),
        "instance": [0.5, 0.5], "feature_names": NAMES, "k": 3,
    }
    protos = client.post("/prototypes", json=body).json()
    assert len(protos) == 3
    assert set(protos[0]) == {"index", "feature_values", "target_value", "distance_to_instance"}


def test_explain_runs_the_loop_with_the_local_llm(monkeypatch):
    llm = FakeLLM(["b decreases the prediction.", "a increases it, b decreases it."])
    monkeypatch.setattr(simpactx.api, "OllamaClient", lambda: llm)
    body = {
        "shap_local": {"a": 0.4, "b": -0.2}, "feature_names": NAMES,
        "domain_context": "ctx", "sr_explanation": "global text",
    }
    data = client.post("/explain", json=body).json()
    assert data["explanation"] == "a increases it, b decreases it."
    assert data["rounds_used"] == 2
    assert data["converged"] is True
    assert data["ef"]["composite"] == 1.0
    assert "global text" in llm.prompts[0]


def test_ef_scores_a_given_text():
    body = {
        "explanation": "a decreases the prediction.",
        "shap_local": {"a": 0.4, "b": -0.2}, "feature_names": NAMES,
    }
    data = client.post("/ef", json=body).json()
    assert data["wrong_direction_features"] == ["a"]
    assert data["missing_top_k_features"] == ["b"]