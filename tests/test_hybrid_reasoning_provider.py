"""
Unit & Integration tests for ADR-004: Decoupled Hybrid Reasoning Provider (Strategy B).

Verifies:
  1. Abstract problem scaffold prompt construction (strictly Tier 2).
  2. Fallback to local deterministic scaffolding on caller absence or policy restriction.
  3. Deterministic SymPy algebraic solving (zero arithmetic hallucination).
  4. Local Evidence Binding under the Untrusted Input Invariant.
  5. Deterministic pedagogical marking scheme synthesis (integer criteria summing to slot marks).
  6. GeneratedQuestion contract conformity for both single-part and multi-part questions.
"""

from dataclasses import dataclass
from typing import List, Optional

import pytest

from core.api.policy_gate import DataDisclosurePolicyGate
from core.generation.agents.generated_question import GeneratedQuestion, SubPart
from core.generation.hybrid_reasoning_provider import (
    AbstractScaffold,
    HybridReasoningProvider,
)
from core.numerical_engine import UniversalFormulaSolver, NumericalEngine


@dataclass
class MockEvidenceUnit:
    id: str
    text: str


class MockLLMCaller:
    """Simulates an LLM returning an abstract problem scaffold without numbers."""

    def __init__(self, response_dict: Optional[dict] = None) -> None:
        self.last_prompt = None
        self.response_dict = response_dict or {
            "scenario_skeleton": "Analyze the transmission efficiency of Satellite Link Budget given transponder parameters.",
            "variables": ["P", "V", "I"],
            "governing_formula": "P = V * I",
            "subpart_directives": [
                "Derive the relationship between power, voltage, and current.",
                "Calculate total power given voltage and current.",
            ],
        }

    def call(self, prompt: str) -> dict:
        self.last_prompt = prompt
        return self.response_dict


def test_build_abstract_scaffold_prompt():
    provider = HybridReasoningProvider()
    prompt = provider.build_abstract_scaffold_prompt(
        domain="Satellite Communication",
        topic="Link Budget",
        bloom_level="L4",
        canonical_verb="Analyze",
        marks=6,
        partition=[2, 2, 2],
    )
    assert "[AION_ABSTRACT_SCAFFOLDING_REQUEST]" in prompt
    assert "Satellite Communication" in prompt
    assert "Link Budget" in prompt
    assert "Analyze" in prompt
    assert "L4" in prompt
    assert "Do NOT solve or calculate numerical answers" in prompt


def test_request_abstract_scaffold_with_llm():
    mock_llm = MockLLMCaller()
    gate = DataDisclosurePolicyGate(env={"AION_ALLOW_EXTERNAL_REASONING": "true"})
    provider = HybridReasoningProvider(llm_caller=mock_llm, policy_gate=gate)

    scaffold = provider.request_abstract_scaffold(
        domain="Satellite Communication",
        topic="Link Budget",
        bloom_level="L4",
        canonical_verb="Analyze",
        marks=6,
        partition=[3, 3],
    )
    assert scaffold.topic == "Link Budget"
    assert scaffold.canonical_verb == "Analyze"
    assert scaffold.governing_formula == "P = V * I"
    assert len(scaffold.subpart_directives) == 2
    assert "[AION_ABSTRACT_SCAFFOLDING_REQUEST]" in mock_llm.last_prompt


def test_request_abstract_scaffold_fallback_when_denied():
    # External reasoning disabled -> fails closed to deterministic local scaffold
    gate = DataDisclosurePolicyGate(env={"AION_ALLOW_EXTERNAL_REASONING": "false"})
    provider = HybridReasoningProvider(llm_caller=None, policy_gate=gate)

    scaffold = provider.request_abstract_scaffold(
        domain="Network Theory",
        topic="Ohm's Law",
        bloom_level="L3",
        canonical_verb="Calculate",
        marks=4,
    )
    assert scaffold.topic == "Ohm's Law"
    assert scaffold.canonical_verb == "Calculate"
    assert "P = V * I" in scaffold.governing_formula


def test_solve_and_bind_locally_multipart_question():
    provider = HybridReasoningProvider()
    scaffold = AbstractScaffold(
        domain="Electrical Engineering",
        topic="Power Dissipation",
        bloom_level="L3",
        canonical_verb="Determine",
        marks=10,
        scenario_skeleton="Determine the power dissipation in a resistive network.",
        variables=["P", "V", "I"],
        governing_formula="P = V * I",
        subpart_directives=["Explain the derivation", "Calculate power"],
    )

    evidence_units = [
        MockEvidenceUnit(id="blk_001", text="Power Dissipation in resistive networks follows Joule's law."),
        MockEvidenceUnit(id="blk_002", text="Unrelated text about sorting algorithms."),
    ]

    gq = provider.solve_and_bind_locally(
        scaffold=scaffold,
        slot_id="module_1_Q1",
        module_id="module_1",
        global_q_idx=1,
        partition=[6, 4],
        local_evidence_units=evidence_units,
        seed=100,
    )

    assert isinstance(gq, GeneratedQuestion)
    assert gq.slot_id == "module_1_Q1"
    assert gq.marks == 10
    assert len(gq.sub_parts) == 2

    # Check SubPart a (6 marks)
    sp_a = gq.sub_parts[0]
    assert sp_a.label == "a"
    assert sp_a.marks == 6
    assert sum(c["marks"] for c in sp_a.marking_scheme) == 6
    assert "blk_001" in sp_a.evidence_block_ids
    assert "blk_002" not in sp_a.evidence_block_ids  # Untrusted input invariant: unrelated chunk not bound!

    # Check SubPart b (4 marks)
    sp_b = gq.sub_parts[1]
    assert sp_b.label == "b"
    assert sp_b.marks == 4
    assert sum(c["marks"] for c in sp_b.marking_scheme) == 4
    assert "P = " in sp_b.solution
    assert "blk_001" in sp_b.evidence_block_ids

    # Check whole question contract
    assert gq.generation_source == "hybrid_reasoning"
    assert gq.is_unresolved is False


def test_solve_and_bind_locally_singlepart_question():
    provider = HybridReasoningProvider()
    scaffold = AbstractScaffold(
        domain="Physics",
        topic="Kinetic Energy",
        bloom_level="L4",
        canonical_verb="Analyze",
        marks=6,
        scenario_skeleton="Analyze kinetic energy under varying velocity.",
        variables=["E", "m", "v"],
        governing_formula="E = 0.5 * m * v**2",
    )

    gq = provider.solve_and_bind_locally(
        scaffold=scaffold,
        slot_id="module_2_Q3",
        module_id="module_2",
        global_q_idx=3,
        partition=[6],
        local_evidence_units=[],
        seed=42,
    )

    assert gq.marks == 6
    assert sum(c["marks"] for c in gq.marking_scheme) == 6
    assert "Analyze" in gq.question_text
    assert "Mathematical consistency verified via SymPy" in gq.solution
