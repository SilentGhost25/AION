"""
Unit tests for SmartLLMCallerAdapter (API-heavy question generation architecture).

Verifies:
  1. API-heavy dispatch when AION_BACKEND=api or cloud keys are present.
  2. Graceful and seamless fallback to local vLLM / Ollama when API caller fails.
  3. Proper pass-through of structured JSON outputs.
"""

from typing import Any, Optional
import pytest

from core.generation.agents.dependency_factory import (
    SmartLLMCallerAdapter,
    default_llm_caller_factory,
)


class MockAPICaller:
    def __init__(self, should_fail: bool = False, response: Any = None) -> None:
        self.should_fail = should_fail
        self.response = response or {"question_text": "API Generated Question", "solution": "API Solution"}
        self.call_count = 0
        self.last_provider_name = "groq"

    def call(self, prompt: str, schema: Optional[dict] = None) -> Any:
        self.call_count += 1
        if self.should_fail:
            raise RuntimeError("API Rate Limit or Network Failure")
        return self.response


class MockLocalCaller:
    def __init__(self, response: Any = None) -> None:
        self.response = response or {"question_text": "Local vLLM Question", "solution": "Local Solution"}
        self.call_count = 0

    def call(self, request: Any) -> Any:
        self.call_count += 1
        from core.generation.robust_llm_caller import LLMResponse
        return LLMResponse(
            success=True,
            text=str(self.response),
            parsed=self.response if isinstance(self.response, dict) else None,
            elapsed_sec=0.1,
        )


def test_smart_caller_uses_api_first(monkeypatch):
    monkeypatch.setenv("AION_BACKEND", "api")
    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "true")

    mock_api = MockAPICaller()
    mock_local = MockLocalCaller()

    adapter = SmartLLMCallerAdapter(local_caller=mock_local, api_caller=mock_api)
    res = adapter.call("Generate a question on Dijkstra algorithm")

    assert mock_api.call_count == 1
    assert mock_local.call_count == 0
    assert res == mock_api.response


def test_smart_caller_falls_back_to_local_on_api_failure(monkeypatch):
    monkeypatch.setenv("AION_BACKEND", "api")
    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "true")

    # API fails
    mock_api = MockAPICaller(should_fail=True)
    mock_local = MockLocalCaller()

    adapter = SmartLLMCallerAdapter(local_caller=mock_local, api_caller=mock_api)
    res = adapter.call("Generate a question on Dijkstra algorithm")

    # Both attempted: API tried first, then fell back to local
    assert mock_api.call_count == 1
    assert mock_local.call_count == 1
    assert res == mock_local.response


def test_smart_caller_local_mode_when_api_disabled(monkeypatch):
    monkeypatch.setenv("AION_BACKEND", "vllm")
    monkeypatch.setenv("AION_INFERENCE_PROVIDER", "local")
    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "false")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    mock_api = MockAPICaller()
    mock_local = MockLocalCaller()

    adapter = SmartLLMCallerAdapter(local_caller=mock_local, api_caller=mock_api)
    res = adapter.call("Generate a question on Dijkstra algorithm")

    # Only local caller should be used
    assert mock_api.call_count == 0
    assert mock_local.call_count == 1
    assert res == mock_local.response


def test_default_llm_caller_factory_returns_smart_adapter():
    adapter = default_llm_caller_factory()
    assert isinstance(adapter, SmartLLMCallerAdapter)
