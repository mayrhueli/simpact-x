# SIMPACT-X

**Local SHAP-based explanation via the SIMPACT-X self-correcting regeneration loop.**

<img src="docs/logo.png" class="dark-light" align="left" width="200px" style="padding: 5px 20px 10px 20px;"/>


For one instance, simpact-x computes KernelSHAP values and finds similar
training rows (prototypes). An LLM turns them into one paragraph of plain
text. The text is then checked against the SHAP values with the Explanation
Fidelity score:

    EF = (direction accuracy + top-k coverage + (rank correlation + 1) / 2) / 3

- direction accuracy: stated direction (increases/decreases) matches the SHAP sign
- top-k coverage: the k most important features are mentioned
- rank correlation: features are mentioned in order of importance

If EF is below 0.7, the wrong directions and missing features are listed in
the next prompt and the LLM writes the paragraph again, up to 3 rounds. The
check is computed from the text, there is no second LLM.

The model to explain is passed as a prediction function, or over REST as an
expression string such as a symbolic regression result. A validated global
explanation of the model (for example from symex) can be passed along and is
then given to the LLM as background.

The folder is called `simpact-x`, the Python package `simpactx`.

## Install

Python 3.10 or newer.

```bash
pip install -e ".[api]"
```

The LLM is an Ollama model built from `infra/llm/local/Modelfile`:

```bash
ollama pull llama3
ollama create llama3-local -f infra/llm/local/Modelfile
```

Or start everything in Docker (API on port 8001):

```bash
docker compose -f infra/docker-compose.yml up -d --wait
bash infra/bootstrap_models.sh
```

## Usage

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from simpactx.explanation.regeneration import regeneration_loop
from simpactx.impact.prototypes import find_prototypes
from simpactx.impact.shap_calculator import compute_shap
from simpactx.llm.client import OllamaClient

data = load_diabetes()
names = list(data.feature_names)
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, random_state=42)
model = LinearRegression().fit(X_train, y_train)

shap = compute_shap(model.predict, X_train, X_test, instance_idx=0, feature_names=names)
prototypes = find_prototypes(X_train, y_train, X_test[0], names, k=3)

result = regeneration_loop(
    shap_local=shap.local_values,
    feature_names=names,
    domain_context="Diabetes progression one year after baseline.",
    explainer=OllamaClient(),
    predicted_value=float(model.predict(X_test[:1])[0]),
    prototypes=prototypes,
)
print(result.explanation)
print(result.ef.composite, result.rounds_used)
```

The same steps over REST (`uvicorn simpactx.api:app --port 8001`):

| Method | Path | Does |
|---|---|---|
| GET | `/health` | liveness |
| POST | `/shap` | SHAP values for one instance of an expression |
| POST | `/prototypes` | similar training rows |
| POST | `/explain` | run the explanation loop |
| POST | `/ef` | score an existing text |

Request and response fields are in `simpactx/schemas.py` and under `/docs`.

## Configuration

| Variable | Default |
|---|---|
| `LOCAL_LLM_BASE_URL` | `http://localhost:11436` |
| `LOCAL_LLM_MODEL` | `llama3-local` |
| `LLM_TIMEOUT_SECONDS` | `120` |
| `LLM_MAX_RETRIES` | `3` |

## Tests

The tests do not need Ollama: the LLM is replaced by a fake.

```bash
pip install -e ".[dev]"
pytest
ruff check .
vulture
```

## Citing

If you are using SIMPACT-X please cite:
```
# simpact-x

Local explanations for single predictions of a regression model.

For one instance, simpact-x computes KernelSHAP values and finds similar
training rows (prototypes). An LLM turns them into one paragraph of plain
text. The text is then checked against the SHAP values with the Explanation
Fidelity score:

    EF = (direction accuracy + top-k coverage + (rank correlation + 1) / 2) / 3

- direction accuracy: stated direction (increases/decreases) matches the SHAP sign
- top-k coverage: the k most important features are mentioned
- rank correlation: features are mentioned in order of importance

If EF is below 0.7, the wrong directions and missing features are listed in
the next prompt and the LLM writes the paragraph again, up to 3 rounds. The
check is computed from the text, there is no second LLM.

The model to explain is passed as a prediction function, or over REST as an
expression string such as a symbolic regression result. A validated global
explanation of the model (for example from symex) can be passed along and is
then given to the LLM as background.

The folder is called `simpact-x`, the Python package `simpactx`.

## Install

Python 3.10 or newer.

```bash
pip install -e ".[api]"
```

The LLM is an Ollama model built from `infra/llm/local/Modelfile`:

```bash
ollama pull llama3
ollama create llama3-local -f infra/llm/local/Modelfile
```

Or start everything in Docker (API on port 8001):

```bash
docker compose -f infra/docker-compose.yml up -d --wait
bash infra/bootstrap_models.sh
```

## Usage

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from simpactx.explanation.regeneration import regeneration_loop
from simpactx.impact.prototypes import find_prototypes
from simpactx.impact.shap_calculator import compute_shap
from simpactx.llm.client import OllamaClient

data = load_diabetes()
names = list(data.feature_names)
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, random_state=42)
model = LinearRegression().fit(X_train, y_train)

shap = compute_shap(model.predict, X_train, X_test, instance_idx=0, feature_names=names)
prototypes = find_prototypes(X_train, y_train, X_test[0], names, k=3)

result = regeneration_loop(
    shap_local=shap.local_values,
    feature_names=names,
    domain_context="Diabetes progression one year after baseline.",
    explainer=OllamaClient(),
    predicted_value=float(model.predict(X_test[:1])[0]),
    prototypes=prototypes,
)
print(result.explanation)
print(result.ef.composite, result.rounds_used)
```

The same steps over REST (`uvicorn simpactx.api:app --port 8001`):

| Method | Path | Does |
|---|---|---|
| GET | `/health` | liveness |
| POST | `/shap` | SHAP values for one instance of an expression |
| POST | `/prototypes` | similar training rows |
| POST | `/explain` | run the explanation loop |
| POST | `/ef` | score an existing text |

Request and response fields are in `simpactx/schemas.py` and under `/docs`.

## Configuration

| Variable | Default |
|---|---|
| `LOCAL_LLM_BASE_URL` | `http://localhost:11436` |
| `LOCAL_LLM_MODEL` | `llama3-local` |
| `LLM_TIMEOUT_SECONDS` | `120` |
| `LLM_MAX_RETRIES` | `3` |

## Tests

The tests do not need Ollama: the LLM is replaced by a fake.

```
@conference{aa9ac42abfba42c290ae850961203ccc,
title = "SIMPACT-X: Enhancing Transparency in Precision Livestock Farming through Data-Supported Explanations",
author = "Mayrhuber, \{Elisabeth Maria\} and Stephan Winkler",
year = "2026",
month = sep,
day = "18",
language = "English",
pages = "157--160",
note = "12th European Conference on Precision Livestock Farming, ECPLF ; Conference date: 14-09-2026 Through 17-09-2026",
url = "https://www.ecplf2026.com/",

}
```
