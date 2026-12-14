import pytest
import requests

from simpactx.llm.client import OllamaClient


class Reply:
    def raise_for_status(self):
        pass

    def json(self):
        return {"response": "  some text \n"}


def test_generate_posts_model_and_prompt(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return Reply()

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://local-llm:11434/")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "my-local")

    out = OllamaClient().generate("hello")

    assert out.text == "some text"
    assert out.model == "my-local"
    assert calls == [(
        "http://local-llm:11434/api/generate",
        {"model": "my-local", "prompt": "hello", "stream": False},
        120,
    )]


def test_gives_up_after_max_retries(monkeypatch):
    def post(url, json, timeout):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")

    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        OllamaClient().generate("hello")