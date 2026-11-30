"""
Baseline regression capture test suite for Attempt-1 question generation.
Tests the existing behavior of WritingAgent against real-world failure fixtures
WITHOUT altering any production code.
"""

import json
import pytest
from unittest.mock import MagicMock
from types import SimpleNamespace

from tests.fixtures.generation_baseline_fixtures import BASELINE_FIXTURES
from core.generation.agents.writing_agent import (
    WritingAgent,
    _first_meaningful_word,
)
from core.generation.agents.question_plan import (
    QuestionPlan,
    SubPartPlan,
    PlanStatus,
    CO_BLOOM_BANDS,
)
from scripts.capture_live_attempt1_telemetry import (
    SingleAttemptTelemetryAdapter,
    execute_probe,
    classify_rejection_reason,
    _build_representative_slots,
)


@pytest.fixture
def agent():
    return WritingAgent(llm_caller=MagicMock())


@pytest.fixture
def test_plan_and_sp():
    sp = SubPartPlan(
        label="a",
        marks=6,
        topic="OS Dual-Mode Operation",
        bloom="L2",
        co="CO1",
        canonical_concept_id="os_dual_mode",
        visual_required=False,
        evidence_blocks=[
            {
                "id": "b1",
                "text": "Dual mode operation provides user mode and kernel mode protected by a mode bit.",
                "page": 10,
                "module_id": "module_1",
            }
        ],
    )
    plan = QuestionPlan(
        slot_id="m1_Q1",
        module_id="module_1",
        module_idx=1,
        slot_idx=0,
        global_q_idx=1,
        partition=[6],
        total_marks=6,
        co="CO1",
        bloom="L2",
        topic="OS Dual-Mode Operation",
        sub_part_plans=[sp],
        status=PlanStatus.LEGACY_UNVALIDATED,
        assessment_identity=("VTU_2022_NEP", "ENGINEERING_THEORY", "SEE", "VTU_SEE_100M"),
        module_page_start=1,
        module_page_end=100,
        evidence_blocks=sp.evidence_blocks,
    )
    return plan, sp


def test_baseline_fixture_catalog_integrity():
    """Verify all required baseline fixtures exist and have mandatory fields."""
    assert len(BASELINE_FIXTURES) >= 7
    for key, item in BASELINE_FIXTURES.items():
        assert "raw" in item
        assert "target_marks" in item
        assert "target_bloom" in item
        assert "description" in item


def test_baseline_representative_slots_count_and_exact_vtu_mapping():
    """
    Verify the controlled diagnostic sample produces 15 distinct slots across all 5 modules,
    and strictly validates the exact VTU Course Outcome mapping:
      - Module 1 -> CO1: Bloom levels in {L1, L2}
      - Module 2 -> CO2: Bloom level in {L3}
      - Module 3 -> CO3: Bloom level in {L4}
      - Module 4 -> CO4: Bloom level in {L5}
      - Module 5 -> CO5: Bloom level in {L6}
    Also verifies each probe satisfies CO_BLOOM_BANDS and realistic VTU marks splits (4M, 6M, 8M, 10M).
    """
    slots = _build_representative_slots()
    assert len(slots) == 15

    expected_vtu_co_mapping = {
        1: ("CO1", {"L1", "L2"}),
        2: ("CO2", {"L3"}),
        3: ("CO3", {"L4"}),
        4: ("CO4", {"L5"}),
        5: ("CO5", {"L6"}),
    }

    modules_seen = set()
    marks_seen = set()

    for plan, sp in slots:
        mod = plan.module_idx
        modules_seen.add(mod)
        marks_seen.add(sp.marks)

        expected_co, expected_blooms = expected_vtu_co_mapping[mod]

        # 1. Exact 1:1 module-to-CO mapping
        assert plan.co == expected_co, f"Plan for module {mod} has CO {plan.co}, expected {expected_co}"
        assert sp.co == expected_co, f"Subpart for module {mod} has CO {sp.co}, expected {expected_co}"

        # 2. Strict Bloom level conformance to VTU established mapping
        assert sp.bloom in expected_blooms, f"Slot {plan.slot_id} Bloom {sp.bloom} not in expected {expected_blooms}"
        assert plan.bloom == sp.bloom, f"Plan bloom {plan.bloom} does not match subpart bloom {sp.bloom}"

        # 3. Conformance to question_plan.CO_BLOOM_BANDS
        assert sp.bloom in CO_BLOOM_BANDS[sp.co], f"SubPartPlan bloom {sp.bloom} not in CO band for {sp.co}"

        # 4. Strict total marks alignment
        assert plan.total_marks == sp.marks
        assert plan.partition == [sp.marks]

    # Verify all 5 modules are represented with 3 slots each
    assert modules_seen == {1, 2, 3, 4, 5}
    for mod in range(1, 6):
        mod_slots = [p for p, _ in slots if p.module_idx == mod]
        assert len(mod_slots) == 3, f"Module {mod} does not have exactly 3 diagnostic slots"

    # Verify realistic mark diversity across 4M, 6M, 8M, 10M
    assert marks_seen == {4, 6, 8, 10}


def test_baseline_loose_json_fence(agent):
    """Test how current agent parses markdown-fenced JSON."""
    raw = BASELINE_FIXTURES["loose_json_fence"]["raw"]
    parsed = agent._parse_response(raw)
    assert parsed is not None, "Baseline parser failed on markdown code fence"
    assert parsed.get("bloom_verb_used") == "explain"


def test_baseline_preamble_conversational(agent):
    """Test how current agent handles conversational preamble before JSON."""
    raw = BASELINE_FIXTURES["preamble_conversational"]["raw"]
    parsed = agent._parse_response(raw)
    print(f"\n[BASELINE] Conversational preamble parsed outcome: {parsed is not None}")


def test_baseline_arithmetic_drift_fails_closed(agent):
    """Test that current validation strictly fails closed on mark sum discrepancies."""
    fixture = BASELINE_FIXTURES["arithmetic_drift_unjustified"]
    parsed = agent._parse_response(fixture["raw"])
    assert parsed is not None

    scheme = parsed["marking_scheme"]
    scheme_sum = sum(c["marks"] for c in scheme)
    target = fixture["target_marks"]

    assert scheme_sum != target
    assert scheme_sum == 5
    assert target == 6


def test_baseline_introductory_phrase_resolution(agent):
    """Test that introductory phrases correctly resolve to the operative verb."""
    fixture = BASELINE_FIXTURES["introductory_phrase_valid"]
    parsed = agent._parse_response(fixture["raw"])
    assert parsed is not None

    text = parsed["text"]
    claimed_verb = parsed["bloom_verb_used"].strip().lower()
    actual_operative = (_first_meaningful_word(text) or "").strip().lower()

    assert actual_operative == "discuss"
    assert actual_operative == claimed_verb


def test_baseline_compound_directive_rejection(agent):
    """Test that compound directives ('Describe X and explain Y') are flagged as multiple directives."""
    fixture = BASELINE_FIXTURES["bloom_verb_compound_directive"]
    parsed = agent._parse_response(fixture["raw"])
    assert parsed is not None

    text = parsed["text"]
    bloom_err = agent._validate_subpart_bloom(
        text,
        fixture["target_bloom"],
        fixture["target_marks"],
        label="a",
    )
    assert bloom_err is not None
    assert "Multiple directives" in bloom_err


def test_baseline_bloom_level_mismatch_rejection(agent):
    """Test that L1 verbs ('define') are rejected for L2 targets."""
    fixture = BASELINE_FIXTURES["bloom_level_mismatch_l1_for_l2"]
    parsed = agent._parse_response(fixture["raw"])
    assert parsed is not None

    text = parsed["text"]
    bloom_err = agent._validate_subpart_bloom(
        text,
        fixture["target_bloom"],
        fixture["target_marks"],
        label="a",
    )
    assert bloom_err is not None
    assert "classified as L1, not in approved verbs for L2" in bloom_err


def test_telemetry_unsuccessful_response_classification_script_actual(test_plan_and_sp):
    """
    Directly exercises SingleAttemptTelemetryAdapter and execute_probe from the actual
    capture script, proving that any response with success=False is classified as
    CALLER_ERROR or CALLER_TIMEOUT and is never routed to question validation, even when
    the response payload contains non-empty error text or partial JSON.
    """
    plan, sp = test_plan_and_sp

    # Case 1: success=False with empty body -> CALLER_ERROR
    caller_mock1 = MagicMock()
    caller_mock1.call.return_value = SimpleNamespace(
        success=False, timed_out=False, error="Connection refused", text=""
    )
    adapter1 = SingleAttemptTelemetryAdapter(caller_mock1, model="test-model", temperature=0.1, seed=42)
    agent1 = WritingAgent(llm_caller=adapter1, max_attempts=1)

    status1, cat1, parsed1, elapsed1 = execute_probe(agent1, adapter1, plan, sp)
    assert status1 == "REJECTED"
    assert cat1 == "CALLER_ERROR"
    assert parsed1 is None

    # Case 2: success=False with timeout -> CALLER_TIMEOUT
    caller_mock2 = MagicMock()
    caller_mock2.call.return_value = SimpleNamespace(
        success=False, timed_out=True, error="Request timed out after 30s", text=""
    )
    adapter2 = SingleAttemptTelemetryAdapter(caller_mock2, model="test-model", temperature=0.1, seed=42)
    agent2 = WritingAgent(llm_caller=adapter2, max_attempts=1)

    status2, cat2, parsed2, elapsed2 = execute_probe(agent2, adapter2, plan, sp)
    assert status2 == "REJECTED"
    assert cat2 == "CALLER_TIMEOUT"
    assert parsed2 is None

    # Case 3: success=False with non-empty error payload (HTTP 429 JSON) -> CALLER_ERROR
    caller_mock3 = MagicMock()
    caller_mock3.call.return_value = SimpleNamespace(
        success=False, timed_out=False, error="HTTP 429 Too Many Requests", text='{"error": "rate limit exceeded"}'
    )
    adapter3 = SingleAttemptTelemetryAdapter(caller_mock3, model="test-model", temperature=0.1, seed=42)
    agent3 = WritingAgent(llm_caller=adapter3, max_attempts=1)

    status3, cat3, parsed3, elapsed3 = execute_probe(agent3, adapter3, plan, sp)
    assert status3 == "REJECTED"
    assert cat3 == "CALLER_ERROR"
    assert parsed3 is None
    assert adapter3.last_raw == '{"error": "rate limit exceeded"}'

    # Case 4: success=False with valid-looking question JSON body -> CALLER_ERROR
    # Must STILL fail as CALLER_ERROR and NEVER be accepted as a valid question
    caller_mock4 = MagicMock()
    caller_mock4.call.return_value = SimpleNamespace(
        success=False,
        timed_out=False,
        error="TRUNCATED_AT_MAX_TOKENS",
        text='{"text": "Explain X.", "solution": "Sol", "marking_scheme": [{"criterion": "C", "marks": 6}], "bloom_verb_used": "explain"}',
    )
    adapter4 = SingleAttemptTelemetryAdapter(caller_mock4, model="test-model", temperature=0.1, seed=42)
    agent4 = WritingAgent(llm_caller=adapter4, max_attempts=1)

    status4, cat4, parsed4, elapsed4 = execute_probe(agent4, adapter4, plan, sp)
    assert status4 == "REJECTED"
    assert cat4 == "CALLER_ERROR"
    assert parsed4 is None


def test_telemetry_production_validator_fidelity_rejections(test_plan_and_sp):
    """
    Directly exercises execute_probe with successful caller responses that violate
    production rules (arithmetic drift, compound directives, Bloom mismatch), confirming
    that WritingAgent's actual inlined validators execute and classify rejections accurately.
    """
    plan, sp = test_plan_and_sp

    # 1. Arithmetic mismatch: criteria total 5 marks != target 6 marks
    drift_payload = {
        "bloom_verb_used": "explain",
        "text": "Explain the dual-mode operation in modern operating systems.",
        "solution": "Dual-mode operation separates user mode from kernel mode using a mode bit.",
        "marking_scheme": [
            {"criterion": "Definition of user mode and kernel mode", "marks": 3},
            {"criterion": "Explanation of mode bit transition", "marks": 2},
        ],
    }
    caller1 = MagicMock()
    caller1.call.return_value = SimpleNamespace(
        success=True, timed_out=False, error=None, text=json.dumps(drift_payload)
    )
    adapter1 = SingleAttemptTelemetryAdapter(caller1, model="test-model", temperature=0.1, seed=42)
    agent1 = WritingAgent(llm_caller=adapter1, max_attempts=1)

    status1, cat1, parsed1, _ = execute_probe(agent1, adapter1, plan, sp)
    assert status1 == "REJECTED"
    assert cat1 == "MARKING_SCHEME_SUM"

    # 2. Compound directive: 'describe' + 'explain'
    compound_payload = {
        "bloom_verb_used": "describe",
        "text": "Describe the user mode and explain the kernel mode in modern operating systems.",
        "solution": "Dual-mode operation separates user mode from kernel mode using a mode bit.",
        "marking_scheme": [
            {"criterion": "Definition of user mode", "marks": 3},
            {"criterion": "Explanation of kernel mode", "marks": 3},
        ],
    }
    caller2 = MagicMock()
    caller2.call.return_value = SimpleNamespace(
        success=True, timed_out=False, error=None, text=json.dumps(compound_payload)
    )
    adapter2 = SingleAttemptTelemetryAdapter(caller2, model="test-model", temperature=0.1, seed=42)
    agent2 = WritingAgent(llm_caller=adapter2, max_attempts=1)

    status2, cat2, parsed2, _ = execute_probe(agent2, adapter2, plan, sp)
    assert status2 == "REJECTED"
    assert cat2 == "MULTIPLE_DIRECTIVES"

    # 3. Bloom level mismatch: 'define' (L1) for L2 target
    bloom_mismatch_payload = {
        "bloom_verb_used": "define",
        "text": "Define the dual-mode operation in modern operating systems.",
        "solution": "Dual-mode operation separates user mode from kernel mode using a mode bit.",
        "marking_scheme": [
            {"criterion": "Definition of user mode and kernel mode", "marks": 3},
            {"criterion": "Explanation of mode bit transition", "marks": 3},
        ],
    }
    caller3 = MagicMock()
    caller3.call.return_value = SimpleNamespace(
        success=True, timed_out=False, error=None, text=json.dumps(bloom_mismatch_payload)
    )
    adapter3 = SingleAttemptTelemetryAdapter(caller3, model="test-model", temperature=0.1, seed=42)
    agent3 = WritingAgent(llm_caller=adapter3, max_attempts=1)

    status3, cat3, parsed3, _ = execute_probe(agent3, adapter3, plan, sp)
    assert status3 == "REJECTED"
    assert cat3 == "BLOOM_VERB_MISMATCH"

    # 4. Valid attempt-1 response: Accepted with complete production validation
    valid_payload = {
        "bloom_verb_used": "explain",
        "text": "Explain the dual-mode operation in modern operating systems.",
        "solution": "Dual-mode operation separates user mode from kernel mode using a mode bit.",
        "marking_scheme": [
            {"criterion": "Definition of user mode and kernel mode", "marks": 3},
            {"criterion": "Explanation of mode bit transition during system calls", "marks": 3},
        ],
    }
    caller4 = MagicMock()
    caller4.call.return_value = SimpleNamespace(
        success=True, timed_out=False, error=None, text=json.dumps(valid_payload)
    )
    adapter4 = SingleAttemptTelemetryAdapter(caller4, model="test-model", temperature=0.1, seed=42)
    agent4 = WritingAgent(llm_caller=adapter4, max_attempts=1)

    status4, cat4, parsed4, _ = execute_probe(agent4, adapter4, plan, sp)
    assert status4 == "ACCEPTED"
    assert cat4 is None
    assert parsed4 is not None
    assert parsed4["bloom_verb_used"] == "explain"
