"""
Unit tests for ADR-004: Data Disclosure Policy Gate.

Verifies:
  1. DataTier classification (Tier 1 Confidential, Tier 2 Abstract Academic, Tier 3 Public Domain).
  2. Fail-closed defaults on empty, whitespace, and ambiguous inputs.
  3. Strict blocking of Tier 1 confidential assets to cloud providers.
  4. Non-bypassable AION_ALLOW_EXTERNAL_REASONING=false default.
  5. Strict prohibition of automatic cloud fallback after local provider attempts.
  6. Integration with APIRouter and HTTPAPICaller.
  7. Institutional data redaction (sanitization).
"""

import pytest

from core.api.policy_gate import (
    DataDisclosurePolicyGate,
    DataTier,
    DisclosureDecision,
    PolicyViolationError,
)
from core.api.providers import APIProvider
from core.api.router import APIRouter, AllProvidersUnavailable


@pytest.fixture
def policy_gate_default():
    """Default policy gate with external reasoning disabled."""
    return DataDisclosurePolicyGate(env={"AION_ALLOW_EXTERNAL_REASONING": "false"})


@pytest.fixture
def policy_gate_external_enabled():
    """Policy gate with external reasoning explicitly authorized."""
    return DataDisclosurePolicyGate(env={"AION_ALLOW_EXTERNAL_REASONING": "true"})


# -----------------------------------------------------------------------------
# 1. Classification Tests
# -----------------------------------------------------------------------------

def test_classify_fail_closed_on_empty(policy_gate_default):
    assert policy_gate_default.classify("") == DataTier.TIER_1_CONFIDENTIAL
    assert policy_gate_default.classify("   \n\t  ") == DataTier.TIER_1_CONFIDENTIAL
    assert policy_gate_default.classify(None) == DataTier.TIER_1_CONFIDENTIAL


def test_classify_tier_1_institutional_indicators(policy_gate_default):
    samples = [
        "VTU Model Question Paper for Computer Networks",
        "Subject Code: BCS303 Data Structures and Applications",
        "Visvesvaraya Technological University Belagavi",
        "Internal Assessment Test IAT-1 for 21CS51",
        "Student USN: 1MS21CS001",
    ]
    for text in samples:
        assert policy_gate_default.classify(text) == DataTier.TIER_1_CONFIDENTIAL


def test_classify_tier_1_confidential_keywords(policy_gate_default):
    samples = [
        "Confidential exam question bank - do not distribute",
        "Official Scheme of Valuation and Answer Key for Module 3",
        "Proprietary instructor solution manual",
        "Internal use only: master marking scheme",
    ]
    for text in samples:
        assert policy_gate_default.classify(text) == DataTier.TIER_1_CONFIDENTIAL


def test_classify_tier_1_source_material_excerpts(policy_gate_default):
    samples = [
        "[SOURCE EXCERPT] Section 3.2: Modulation index for frequency modulation...",
        "Based on the provided evidence in block_id 45, explain link budget.",
        "Refer to the attached notes for evidence_summary.",
    ]
    for text in samples:
        assert policy_gate_default.classify(text) == DataTier.TIER_1_CONFIDENTIAL


def test_classify_tier_2_abstract_scaffolding(policy_gate_default):
    text = (
        "[AION_ABSTRACT_SCAFFOLDING_REQUEST]\n"
        "Domain: Satellite Communication\n"
        "Topic: Link Budget\n"
        "Target Bloom Level: L4\n"
        "Directive: Analyze\n"
        "Propose an abstract problem scenario with variable placeholders."
    )
    assert policy_gate_default.classify(text) == DataTier.TIER_2_ABSTRACT_ACADEMIC


def test_classify_tier_3_public_domain(policy_gate_default):
    text = (
        "Standard Bloom taxonomy level definitions:\n"
        "L1: Remember, L2: Understand, L3: Apply, L4: Analyze, L5: Evaluate, L6: Create.\n"
        "Output format is standard JSON schema with string keys."
    )
    assert policy_gate_default.classify(text) == DataTier.TIER_3_PUBLIC_DOMAIN


# -----------------------------------------------------------------------------
# 2. Authorization Tests (Default: AION_ALLOW_EXTERNAL_REASONING=false)
# -----------------------------------------------------------------------------

def test_local_provider_always_authorized(policy_gate_default):
    decision_vllm = policy_gate_default.authorize("Confidential VTU BCS303 text", "vllm_local")
    assert decision_vllm.allowed is True
    assert decision_vllm.tier == DataTier.TIER_1_CONFIDENTIAL

    decision_ollama = policy_gate_default.authorize("Confidential VTU BCS303 text", "ollama_local")
    assert decision_ollama.allowed is True


def test_cloud_provider_denied_when_external_disabled(policy_gate_default):
    # Even for Tier 2 abstract text, cloud is blocked if external reasoning is false
    scaffold_text = "[AION_ABSTRACT_SCAFFOLDING_REQUEST] Abstract problem framework"
    decision = policy_gate_default.authorize(scaffold_text, "groq")
    assert decision.allowed is False
    assert "External reasoning is disabled" in decision.reason

    decision_nim = policy_gate_default.authorize(scaffold_text, "nvidia_nim")
    assert decision_nim.allowed is False


# -----------------------------------------------------------------------------
# 3. Authorization Tests (Enabled: AION_ALLOW_EXTERNAL_REASONING=true)
# -----------------------------------------------------------------------------

def test_tier_1_strictly_denied_to_cloud_even_if_external_enabled(policy_gate_external_enabled):
    confidential_text = "VTU BCS303 Module 2 Scheme of Valuation"
    decision = policy_gate_external_enabled.authorize(confidential_text, "groq")
    assert decision.allowed is False
    assert decision.tier == DataTier.TIER_1_CONFIDENTIAL
    assert "TIER_1_CONFIDENTIAL" in decision.reason


def test_tier_2_allowed_to_cloud_when_external_enabled(policy_gate_external_enabled):
    scaffold_text = "[AION_ABSTRACT_SCAFFOLDING_REQUEST] Abstract satellite comm link budget"
    decision = policy_gate_external_enabled.authorize(scaffold_text, "groq")
    assert decision.allowed is True
    assert decision.tier == DataTier.TIER_2_ABSTRACT_ACADEMIC
    assert decision.sanitized_payload is not None


# -----------------------------------------------------------------------------
# 4. Prohibition of Automatic Cloud Fallback
# -----------------------------------------------------------------------------

def test_no_cloud_fallback_after_local_attempt(policy_gate_external_enabled):
    scaffold_text = "[AION_ABSTRACT_SCAFFOLDING_REQUEST] Abstract scenario"
    # Local provider was attempted first and failed
    attempted = ["vllm_local"]

    # Trying to fail over to cloud model groq
    decision = policy_gate_external_enabled.authorize(
        payload=scaffold_text,
        provider_name="groq",
        attempted_providers=attempted,
    )
    assert decision.allowed is False
    assert "Automatic fallback from local provider to cloud is strictly prohibited" in decision.reason


# -----------------------------------------------------------------------------
# 5. Sanitization & Data Minimization
# -----------------------------------------------------------------------------

def test_sanitize_redacts_institutional_identifiers(policy_gate_default):
    text = "VTU university guidelines for course code BCS303 with exam IAT-1"
    sanitized = policy_gate_default.sanitize_abstract_payload(text)
    assert "VTU" not in sanitized
    assert "BCS303" not in sanitized
    assert "IAT-1" not in sanitized
    assert "[REDACTED_INSTITUTIONAL_ID]" in sanitized


# -----------------------------------------------------------------------------
# 6. Integration with APIRouter
# -----------------------------------------------------------------------------

def test_router_filters_cloud_when_external_disabled():
    local_p = APIProvider(
        name="vllm_local",
        base_url="http://localhost:8000/v1",
        api_key_env="VLLM_API_KEY",
        rpm_limit=1000,
        rpd_limit=None,
        text_models=["qwen2.5:14b"],
        priority=5,
    )
    cloud_p = APIProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        rpm_limit=30,
        rpd_limit=None,
        text_models=["llama-3.3-70b"],
        priority=20,
    )

    env = {"AION_ALLOW_EXTERNAL_REASONING": "false", "GROQ_API_KEY": "fake_key"}
    router = APIRouter(providers=[local_p, cloud_p], env=env)

    # For any payload, cloud provider is filtered out
    selected = router.select(payload="[AION_ABSTRACT_SCAFFOLDING_REQUEST] Abstract text")
    assert selected.name == "vllm_local"

    # If local is excluded, router raises AllProvidersUnavailable rather than falling back to groq
    with pytest.raises(AllProvidersUnavailable):
        router.select(payload="Abstract text", exclude=["vllm_local"])


def test_router_blocks_tier_1_to_cloud_even_if_external_enabled():
    local_p = APIProvider(
        name="vllm_local",
        base_url="http://localhost:8000/v1",
        api_key_env="VLLM_API_KEY",
        rpm_limit=1000,
        rpd_limit=None,
        text_models=["qwen2.5:14b"],
        priority=5,
    )
    cloud_p = APIProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        rpm_limit=30,
        rpd_limit=None,
        text_models=["llama-3.3-70b"],
        priority=20,
    )

    env = {"AION_ALLOW_EXTERNAL_REASONING": "true", "GROQ_API_KEY": "fake_key"}
    router = APIRouter(providers=[local_p, cloud_p], env=env)

    tier_1_payload = "VTU University internal question bank for 21CS51"
    # Even if local is excluded, Tier 1 is NEVER sent to groq
    with pytest.raises(AllProvidersUnavailable):
        router.select(payload=tier_1_payload, exclude=["vllm_local"])


# -----------------------------------------------------------------------------
# 7. Pipeline Prompt Compatibility & Sanitized Wire Dispatch
# -----------------------------------------------------------------------------

def test_writing_evaluation_and_refinement_prompts_allowed_when_external_enabled(policy_gate_external_enabled):
    writing_prompt = (
        "[SUBPART CONTRACT]\nSubpart: (a)\nMarks: 6\nBloom level: L4\n"
        "[TOPIC]\nSHA256 Hashing in VTU BCS303\n"
        "[TASK]\nGenerate ONE L4-level sub-question (a) worth 6 marks aligned with CO1.\n"
        "Provide a complete solution and a marking scheme totaling exactly 6 marks.\n"
        "Return ONLY valid JSON."
    )
    eval_prompt = (
        "You are an exam question auditor.\n[QUESTIONS TO EVALUATE]\n"
        "slot_id: module_1_Q1\nevidence_summary: Link budget analysis\n"
    )
    repair_prompt = (
        "[SUBPART REPAIR TASK]\nTarget subpart: (a)\n"
        "[REPAIR INSTRUCTIONS]\nThe criteria in 'marking_scheme' MUST sum exactly to 6 marks."
    )

    for prompt in (writing_prompt, eval_prompt, repair_prompt):
        decision = policy_gate_external_enabled.authorize(prompt, "groq")
        assert decision.allowed is True, f"Prompt unexpectedly blocked: {decision.reason}"
        assert decision.tier == DataTier.TIER_2_ABSTRACT_ACADEMIC


def test_sanitize_preserves_technical_codes_and_redacts_course_codes(policy_gate_default):
    text = "Analyze SHA256 and AES128 encryption for VTU course BCS303 and 21CS51."
    sanitized = policy_gate_default.sanitize_abstract_payload(text)
    assert "SHA256" in sanitized
    assert "AES128" in sanitized
    assert "VTU" not in sanitized
    assert "BCS303" not in sanitized
    assert "21CS51" not in sanitized


def test_http_caller_dispatches_sanitized_payload_and_overrides():
    from unittest.mock import MagicMock
    from core.api.http_caller import HTTPAPICaller

    cloud_p = APIProvider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        rpm_limit=30,
        rpd_limit=None,
        text_models=["llama-3.3-70b-versatile"],
        priority=10,
    )
    env = {"AION_ALLOW_EXTERNAL_REASONING": "true", "GROQ_API_KEY": "fake_key"}
    router = APIRouter(providers=[cloud_p], env=env)

    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"text": "Analyze Dijkstra", "solution": "Steps", "marking_scheme": [{"criterion": "All", "marks": 6}]}'}}],
        "usage": {"total_tokens": 50},
    }
    mock_session.post.return_value = mock_resp

    caller = HTTPAPICaller(router=router, env=env, session=mock_session)
    prompt = (
        "[SUBPART CONTRACT]\nModule: module_1\n"
        "[TOPIC]\nVTU BCS303 Link State Routing\n"
        "Generate ONE L4-level sub-question (a) worth 6 marks.\n"
        "Provide a complete solution and a marking scheme totaling exactly 6 marks."
    )
    res = caller.call(prompt, schema={"type": "object"}, temperature=0.0, seed=99)

    assert isinstance(res, dict)
    assert caller.last_provider_name == "groq"
    sent_json = mock_session.post.call_args.kwargs["json"]
    sent_prompt = sent_json["messages"][0]["content"]
    assert "VTU" not in sent_prompt
    assert "BCS303" not in sent_prompt
    assert "[REDACTED_INSTITUTIONAL_ID]" in sent_prompt
    assert sent_json["temperature"] == 0.0
    assert sent_json["seed"] == 99
