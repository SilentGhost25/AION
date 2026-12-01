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


def test_smart_caller_local_fallback_is_never_api_backend(monkeypatch):
    monkeypatch.setenv("AION_BACKEND", "api")
    monkeypatch.delenv("AION_LOCAL_BACKEND", raising=False)

    adapter = SmartLLMCallerAdapter()
    # Even with AION_BACKEND=api, the internal fallback must be strictly 'vllm' or 'ollama'
    assert adapter._local_adapter._caller.backend in ("vllm", "ollama")


def test_smart_caller_tracks_provider_and_forwards_params(monkeypatch):
    monkeypatch.setenv("AION_BACKEND", "api")
    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "true")

    captured = {}

    class ParamTrackingAPICaller:
        last_provider_name = "nvidia_nim"

        def call(self, prompt: str, schema: Optional[dict] = None, temperature: Optional[float] = None, seed: Optional[int] = None):
            captured["temperature"] = temperature
            captured["seed"] = seed
            return {"text": "Analyze congestion control", "solution": "Sol", "marking_scheme": [{"criterion": "C1", "marks": 6}]}

    adapter = SmartLLMCallerAdapter(local_caller=MockLocalCaller(), api_caller=ParamTrackingAPICaller())
    adapter.call("Prompt", schema={"type": "object"}, seed=123, temperature=0.0)

    assert captured == {"temperature": 0.0, "seed": 123}
    assert adapter.last_provider_name == "nvidia_nim"


def _ensure_test_blueprint():
    from core.generation.assessment_config import AssessmentConfig, AssessmentRegistry
    cfg = AssessmentConfig(
        scheme_id="VTU_2022_NEP",
        course_type="AEC_GENERAL_THEORY",
        assessment_type="CIE_IAT",
        blueprint_id="VTU_AEC_ANNEXURE_II",
        total_marks_per_question=10,
        permitted_partitions=((6, 4), (4, 6), (5, 5), (7, 3), (3, 7), (10,)),
        max_subparts=2,
        reference_source="Test fixture baseline",
    )
    AssessmentRegistry.register(cfg)


def test_writing_agent_records_api_generation_source():
    from core.generation.agents.base import AgentContext
    from core.generation.agents.question_plan import QuestionPlan, SubPartPlan, PlanStatus
    from core.generation.agents.writing_agent import WritingAgent

    _ensure_test_blueprint()

    class FakeAPISmartCaller:
        last_provider_name = "groq"

        def call(self, prompt, schema=None, image_path=None, seed=None, temperature=None):
            if "Subpart: (a)" in prompt:
                return {
                    "text": "Explain the three-way handshake mechanism used in TCP connection establishment.",
                    "solution": "SYN, SYN-ACK, ACK steps.",
                    "marking_scheme": [{"criterion": "Handshake steps", "marks": 6}],
                    "bloom_verb_used": "explain",
                }
            return {
                "text": "Describe the purpose of sequence numbers during TCP session teardown.",
                "solution": "FIN and ACK sequence tracking.",
                "marking_scheme": [{"criterion": "Teardown sequence", "marks": 4}],
                "bloom_verb_used": "describe",
            }

    ev_a = [{"id": "blk_a1", "text": "TCP establishes connections using a three-way SYN, SYN-ACK, ACK handshake.", "page": 1, "block_role": "BODY", "module_id": "module_1"}]
    ev_b = [{"id": "blk_b1", "text": "TCP session teardown exchanges FIN and ACK packets tracking sequence numbers.", "page": 2, "block_role": "BODY", "module_id": "module_1"}]
    sp_a = SubPartPlan(
        label="a", marks=6, bloom="L2", co="CO1", topic="TCP Handshake",
        canonical_concept_id="tcp_handshake", evidence_blocks=ev_a,
    )
    sp_b = SubPartPlan(
        label="b", marks=4, bloom="L2", co="CO1", topic="TCP Teardown",
        canonical_concept_id="tcp_teardown", evidence_blocks=ev_b,
    )
    plan = QuestionPlan(
        slot_id="module_1_Q1",
        module_id="module_1",
        module_idx=1,
        slot_idx=0,
        global_q_idx=1,
        total_marks=10,
        partition=[6, 4],
        bloom="L2",
        co="CO1",
        topic="TCP Protocol",
        status=PlanStatus.PLANNED,
        sub_part_plans=[sp_a, sp_b],
        evidence_blocks=ev_a + ev_b,
        module_page_start=1,
        module_page_end=2,
        assessment_identity=("VTU_2022_NEP", "AEC_GENERAL_THEORY", "CIE_IAT", "VTU_AEC_ANNEXURE_II"),
    )
    agent = WritingAgent(llm_caller=FakeAPISmartCaller(), enable_irt=False)
    res = agent.run(AgentContext(plans=[plan]))
    assert res.success is True
    assert len(res.payload.questions) == 1, f"Failures: {res.payload.failures}"
    gq = res.payload.questions[0]
    assert gq.generation_source == "api"
    assert gq.telemetry["provider"] == "groq"


def test_default_vlm_caller_factory_uses_router_when_external_enabled(monkeypatch):
    from core.api.vlm_caller import RouterVLMCaller
    from core.generation.agents.dependency_factory import default_vlm_caller_factory

    monkeypatch.delenv("AION_VLM_URL", raising=False)
    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "true")
    monkeypatch.setenv("NVIDIA_API_KEY", "fake_nim_key")
    vlm = default_vlm_caller_factory()
    assert isinstance(vlm, RouterVLMCaller)

    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "false")
    assert default_vlm_caller_factory() is None


def test_preflight_accepts_api_mode_when_configured(monkeypatch):
    import scripts.preflight as preflight

    monkeypatch.setenv("AION_BACKEND", "api")
    monkeypatch.setenv("AION_ALLOW_EXTERNAL_REASONING", "true")
    monkeypatch.setenv("GROQ_API_KEY", "fake_groq_key")
    preflight.env_required()  # should not raise

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_AI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="requires at least one cloud API key"):
        preflight.env_required()


def test_writing_agent_hybrid_scaffolding_rescue(monkeypatch):
    from core.generation.agents.base import AgentContext
    from core.generation.agents.question_plan import QuestionPlan, SubPartPlan, PlanStatus
    from core.generation.agents.writing_agent import WritingAgent
    from core.generation.hybrid_reasoning_provider import HybridReasoningProvider

    _ensure_test_blueprint()
    monkeypatch.setenv("AION_ENABLE_HYBRID_SCAFFOLDING", "true")

    class FailingSubpartBLLM:
        last_provider_name = "groq"

        def call(self, prompt, schema=None, image_path=None, seed=None, temperature=None):
            if "Subpart: (a)" in prompt:
                return {
                    "text": "Explain the principle of Link Budget in satellite communication.",
                    "solution": "EIRP and path loss balance.",
                    "marking_scheme": [{"criterion": "Principle", "marks": 6}],
                    "bloom_verb_used": "explain",
                }
            # Simulate invalid/malformed LLM output for subpart (b) so Strategy B rescues it
            return "not valid json"

    ev_a = [{"id": "blk_a1", "text": "Link Budget tracks received power and EIRP.", "page": 1, "block_role": "BODY", "module_id": "module_1"}]
    ev_b = [{"id": "blk_b1", "text": "Power Dissipation follows Joule law P = V * I.", "page": 2, "block_role": "BODY", "module_id": "module_1"}]
    sp_a = SubPartPlan(
        label="a", marks=6, bloom="L2", co="CO2", topic="Link Budget",
        canonical_concept_id="link_budget", evidence_blocks=ev_a,
    )
    sp_b = SubPartPlan(
        label="b", marks=4, bloom="L3", co="CO2", topic="Power Dissipation",
        canonical_concept_id="power_dissipation", evidence_blocks=ev_b,
    )
    plan = QuestionPlan(
        slot_id="module_1_Q1",
        module_id="module_1",
        module_idx=1,
        slot_idx=0,
        global_q_idx=1,
        total_marks=10,
        partition=[6, 4],
        bloom="L3",
        co="CO2",
        topic="Link Budget and Power",
        status=PlanStatus.PLANNED,
        sub_part_plans=[sp_a, sp_b],
        evidence_blocks=ev_a + ev_b,
        module_page_start=1,
        module_page_end=2,
        constraints={"subpart_blooms": {"a": "L2", "b": "L3"}},
        assessment_identity=("VTU_2022_NEP", "AEC_GENERAL_THEORY", "CIE_IAT", "VTU_AEC_ANNEXURE_II"),
    )

    hybrid = HybridReasoningProvider(llm_caller=None)
    agent = WritingAgent(
        llm_caller=FailingSubpartBLLM(),
        hybrid_provider=hybrid,
        max_attempts=1,
        enable_irt=False,
    )
    res = agent.run(AgentContext(plans=[plan]))
    assert res.success is True
    assert len(res.payload.questions) == 1, f"Failures: {res.payload.failures}"
    gq = res.payload.questions[0]
    assert len(gq.sub_parts) == 2
    assert sum(c["marks"] for c in gq.sub_parts[1].marking_scheme) == 4
    assert "SymPy" in gq.sub_parts[1].solution
