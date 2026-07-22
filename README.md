# SIMPACT-X

**Local SHAP-based explanation via the SIMPACT-X self-correcting regeneration loop.**

<img src="docs/logo.png" class="dark-light" align="left" width="200px" style="padding: 5px 20px 10px 20px;"/>

simpactx computes local SHAP values for a test instance, finds representative
training prototypes via KMeans, and synthesises a grounded natural-language
explanation through a self-correcting LLM loop with EF validation and critic scoring.

This module is self-contained. It has no runtime dependency on symex or veritas.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness probe |
| POST | `/shap` | Compute global (mean \|SHAP\|) + local SHAP values |
| POST | `/prototypes` | Find k nearest training prototypes |
| POST | `/explain` | Run SIMPACT-X regeneration loop; returns local explanation + EF metrics |
| POST | `/ef` | Compute EF metrics for a pre-generated explanation (post-hoc scoring) |

Full schema: see `simpactx/schemas.py` or `GET /docs` (OpenAPI).

---

## Quick Start

**Install:**
```bash
pip install -e ".[api]"
```

**Run the API server:**
```bash
uvicorn simpactx.api:app --port 8001 --reload
```

**Build the Docker image:**
```bash
docker build -t simpactx-api .
docker run -p 8001:8001 \
  -e LOCAL_LLM_BASE_URL=http://localhost:11436 \
  simpactx-api
```

**Run tests:**
```bash
pip install -e ".[dev]"
pytest
```

---

## Package Layout

```
simpactx/
├── impact/
│   ├── shap_calculator.py      compute_shap() → SHAPResult (KernelExplainer)
│   └── prototypes.py           find_prototypes() → list[Prototype]
├── explanation/
│   ├── regeneration.py         regeneration_loop() → RegenerationResult
│   └── critic.py               run_critic() → CriticResult (LLM quality score)
├── fidelity/
│   ├── explanation_fidelity.py EFResult: direction_accuracy, top_k_coverage,
│   │                           rank_correlation, composite
│   └── model_fidelity.py       model-level fidelity metrics
├── llm/
│   ├── client.py               OllamaClient (local-llm endpoint)
│   └── health.py               check_endpoint() → bool
├── sr_eval.py                  evaluate_expression(expr_str, X, feature_names)
├── schemas.py                  Pydantic request/response models
└── api.py                      FastAPI application
tests/
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LOCAL_LLM_BASE_URL` | `http://local-llm:11434` | Ollama local-llm endpoint |
| `LOCAL_LLM_MODEL` | `llama3-local` | Model name for local explanations |

---

## SIMPACT-X Regeneration Loop

```
for round in range(max_rounds):
    explanation = local_llm(shap_local, prototypes, sr_explanation, domain_context)

    if use_validator:
        ef = compute_ef(explanation, shap_local, feature_names)
        if ef.composite < threshold → regenerate with EF feedback

    if use_critic:
        critique = critic_llm(explanation)
        if critique.score < threshold → regenerate with critic feedback

    return (explanation, converged=True)
```

**EFResult metrics:**
- `direction_accuracy` — fraction of features with correct SHAP direction in text
- `top_k_coverage` — fraction of top-k SHAP features mentioned
- `rank_correlation` — Spearman ρ between text emphasis and SHAP rank
- `composite` — weighted average of the three

---

## `POST /shap` Request

```json
{
  "expression_str": "3*x0 - 2*x1**2",
  "feature_names": ["age", "bmi"],
  "X_train": [[...], ...],
  "X_test":  [[...], ...],
  "instance_idx": 0,
  "max_background": 100
}
```

## `POST /explain` Request

```json
{
  "shap_local": {"age": 0.42, "bmi": -0.18},
  "feature_names": ["age", "bmi"],
  "domain_context": "Medical prediction model for diabetes progression.",
  "instance_values": {"age": 55, "bmi": 28.5},
  "predicted_value": 172.3,
  "sr_explanation": "The model increases with age and decreases sharply with high BMI.",
  "prototypes": [...],
  "use_validator": true,
  "use_critic": true,
  "max_rounds": 3,
  "top_k": 3
}
```

## Citing

If you are using SIMPACT-X please cite:
```
TODO
Elisabeth Mayrhuber and Stephan Winkler
ECPLF Paper
DOI: 12.3456/cool-stuff TODO!
```
