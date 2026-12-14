from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import requests


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_s: float


class OllamaClient:
    def __init__(self) -> None:
        self.base_url = os.environ.get("LOCAL_LLM_BASE_URL", "http://localhost:11436").rstrip("/")
        self.model = os.environ.get("LOCAL_LLM_MODEL", "llama3-local")
        self.timeout = int(os.environ.get("LLM_TIMEOUT_SECONDS", "120"))
        self.max_retries = int(os.environ.get("LLM_MAX_RETRIES", "3"))

    def generate(self, prompt: str) -> LLMResponse:
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        url = f"{self.base_url}/api/generate"

        last_exc = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.monotonic()
                resp = requests.post(url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                text = resp.json().get("response", "")
                return LLMResponse(text.strip(), self.model, time.monotonic() - t0)
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)

        raise RuntimeError(
            f"OllamaClient(local) failed after {self.max_retries} attempts: {last_exc}"
        )