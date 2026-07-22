"""Smoke tests for the simpactx REST API.

/shap and /explain require either live Ollama (for /explain) or a running
SHAP computation (for /shap).  We test:
  - /health schema
  - /prototypes — pure numpy, no LLM
  - /shap payload validation (422 on bad input)
  - /explain payload validation
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from simpactx.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "service": "simpactx"}


def test_openapi_schema_present():
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    assert "/shap" in paths
    assert "/prototypes" in paths
    assert "/explain" in paths


def test_prototypes_returns_correct_shape():
    """Prototype finding is pure numpy — no LLM required."""
    rng = np.random.default_rng(7)
    X_train = rng.uniform(0, 1, (40, 2)).tolist()
    y_train = rng.uniform(0, 1, 40).tolist()
    instance = rng.uniform(0, 1, 2).tolist()

    payload = {
        "X_train": X_train,
        "y_train": y_train,
        "instance": instance,
        "feature_names": ["a", "b"],
        "k": 3,
    }
    r = client.post("/prototypes", json=payload)
    assert r.status_code == 200, r.text
    protos = r.json()
    assert len(protos) == 3
    for p in protos:
        assert {"index", "feature_values", "target_value", "distance_to_instance"} <= p.keys()
        assert "a" in p["feature_values"]
        assert "b" in p["feature_values"]


def test_prototypes_k_clipped_to_n_samples():
    """k > n_train → returns min(k, n_train) prototypes."""
    X_train = [[float(i), float(i)] for i in range(5)]
    y_train = [float(i) for i in range(5)]
    payload = {
        "X_train": X_train, "y_train": y_train,
        "instance": [2.0, 2.0], "feature_names": ["x0", "x1"], "k": 10,
    }
    r = client.post("/prototypes", json=payload)
    assert r.status_code == 200
    assert len(r.json()) <= 5


def test_shap_bad_payload_returns_422():
    r = client.post("/shap", json={"X_train": [[1, 2]]})
    assert r.status_code == 422


def test_explain_bad_payload_returns_422():
    r = client.post("/explain", json={"shap_local": {"x0": 0.1}})
    assert r.status_code == 422


def test_shap_linear_expression():
    """SHAP on a perfectly linear expression: x0 + x1.  No LLM."""
    rng = np.random.default_rng(42)
    n = 30
    X = rng.uniform(0, 1, (n, 2))
    X_train = X[:20].tolist()
    X_test  = X[20:].tolist()

    payload = {
        "expression_str": "x0 + x1",
        "feature_names": ["x0", "x1"],
        "X_train": X_train,
        "X_test":  X_test,
        "instance_idx": 0,
        "max_background": 10,
    }
    r = client.post("/shap", json=payload, timeout=60)
    assert r.status_code == 200, r.text
    data = r.json()
    assert set(data["local_values"].keys()) == {"x0", "x1"}
    assert set(data["global_importance"].keys()) == {"x0", "x1"}
