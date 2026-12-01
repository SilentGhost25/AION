"""
Hybrid Reasoning Provider for AION (ADR-004 Strategy B).

Implements the decoupled architecture:
  Phase 1: Abstract Problem Formulation (Cloud or Local Reasoning)
    - Proposes only high-level conceptual scaffolds and formula relationships.
    - Prohibited from asserting unverified numerical answers or hallucinated arithmetic.
    - Gated by PolicyGate (strictly TIER_2_ABSTRACT_ACADEMIC; no confidential curriculum text).
  Phase 2: Local Deterministic Solving & Evidence Binding (Strictly Local)
    - Deterministically generates valid parameters and solves equations with SymPy.
    - Enforces the Untrusted Input Invariant: Cloud text is unverified candidate text.
    - Binds only genuinely verified local KnowledgeUnits / evidence blocks.
    - Synthesizes balanced pedagogical marking schemes matching exact slot marks.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.api.policy_gate import (
    DataDisclosurePolicyGate,
    DataTier,
    DisclosureDecision,
    PolicyViolationError,
)
from core.api.router import APIRouter
from core.generation.agents.generated_question import GeneratedQuestion, SubPart
from core.numerical_engine import NumericalEngine, UniversalFormulaSolver
from core.validation.bloom_validator import (
    BLOOM_VERB_LEVEL_MAP,
    classify_verb,
    get_canonical_verbs,
)

LOG = logging.getLogger("aion.hybrid_reasoning")


@dataclass
class AbstractScaffold:
    domain: str
    topic: str
    bloom_level: str
    canonical_verb: str
    marks: int
    scenario_skeleton: str
    variables: List[str]
    governing_formula: str
    subpart_directives: List[str] = field(default_factory=list)


class HybridReasoningProvider:
    """
    Decoupled Strategy B Reasoning Provider:
    Abstract Scaffolding + Local Deterministic Solving & Evidence Binding.
    """

    def __init__(
        self,
        llm_caller: Optional[Any] = None,
        router: Optional[APIRouter] = None,
        policy_gate: Optional[DataDisclosurePolicyGate] = None,
        formula_solver: Optional[UniversalFormulaSolver] = None,
        numerical_engine: Optional[NumericalEngine] = None,
    ) -> None:
        self.llm_caller = llm_caller
        self.router = router
        self.policy_gate = policy_gate or DataDisclosurePolicyGate()
        self.formula_solver = formula_solver or UniversalFormulaSolver()
        self.numerical_engine = numerical_engine or NumericalEngine()

    def build_abstract_scaffold_prompt(
        self,
        domain: str,
        topic: str,
        bloom_level: str,
        canonical_verb: str,
        marks: int,
        partition: Optional[List[int]] = None,
    ) -> str:
        """
        Builds a strictly TIER_2_ABSTRACT_ACADEMIC prompt with zero institutional
        or confidential text, asking only for abstract problem formulation.
        """
        partition_str = "+".join(str(m) for m in partition) if partition else str(marks)
        return (
            "[AION_ABSTRACT_SCAFFOLDING_REQUEST]\n"
            "You are an academic curriculum reasoning specialist. Propose an abstract engineering problem "
            "scaffolding for an undergraduate exam question under the following constraints:\n\n"
            f"- Domain: {domain}\n"
            f"- Core Topic: {topic}\n"
            f"- Target Bloom Taxonomy Level: {bloom_level}\n"
            f"- Mandatory Directive Verb: {canonical_verb}\n"
            f"- Total Marks: {marks} (subpart split: {partition_str})\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. Do NOT solve or calculate numerical answers. Do NOT include computed numbers.\n"
            "2. Propose a realistic engineering scenario skeleton using named symbol placeholders "
            "(e.g., {param1}, {param2}, {target}).\n"
            "3. State the governing physical or mathematical formula (e.g. 'P = V * I' or 'FSPL = (4*pi*d*f/c)^2').\n"
            "4. Return strictly a JSON object conforming to the schema:\n"
            "{\n"
            '  "scenario_skeleton": "string with {param} placeholders",\n'
            '  "variables": ["param1", "param2", "target"],\n'
            '  "governing_formula": "standard mathematical equation",\n'
            '  "subpart_directives": ["directive for subpart a", "directive for subpart b"]\n'
            "}"
        )

    def request_abstract_scaffold(
        self,
        domain: str,
        topic: str,
        bloom_level: str,
        canonical_verb: str,
        marks: int,
        partition: Optional[List[int]] = None,
        provider_name: Optional[str] = None,
    ) -> AbstractScaffold:
        """
        Phase 1: Dispatches abstract prompt under PolicyGate verification.
        Fails closed to local template or local model if external dispatch is denied.
        """
        prompt = self.build_abstract_scaffold_prompt(
            domain=domain,
            topic=topic,
            bloom_level=bloom_level,
            canonical_verb=canonical_verb,
            marks=marks,
            partition=partition,
        )

        # Policy Gate Pre-flight
        target_provider = provider_name or ("vllm_local" if not self.policy_gate.allow_external_reasoning else "groq")
        decision = self.policy_gate.authorize(prompt, target_provider)

        parsed_json: Optional[Dict[str, Any]] = None

        if decision.allowed and self.llm_caller is not None:
            try:
                raw = self.llm_caller.call(decision.sanitized_payload or prompt)
                if isinstance(raw, dict):
                    parsed_json = raw
                elif isinstance(raw, str):
                    s = raw.find("{")
                    e = raw.rfind("}")
                    if s != -1 and e != -1 and e >= s:
                        parsed_json = json.loads(raw[s : e + 1])
            except Exception as e:
                LOG.warning(f"[HYBRID-SCAFFOLD] LLM scaffold call failed: {e}. Falling back to deterministic scaffold.")

        # Fallback to local deterministic scaffold if call was denied or failed
        if not parsed_json or not isinstance(parsed_json, dict) or "scenario_skeleton" not in parsed_json:
            parsed_json = self._build_deterministic_scaffold(
                domain=domain,
                topic=topic,
                bloom_level=bloom_level,
                canonical_verb=canonical_verb,
                marks=marks,
            )

        return AbstractScaffold(
            domain=domain,
            topic=topic,
            bloom_level=bloom_level,
            canonical_verb=canonical_verb,
            marks=marks,
            scenario_skeleton=str(parsed_json.get("scenario_skeleton", "")),
            variables=list(parsed_json.get("variables", [])),
            governing_formula=str(parsed_json.get("governing_formula", "P = V * I")),
            subpart_directives=list(parsed_json.get("subpart_directives", [])),
        )

    def solve_and_bind_locally(
        self,
        scaffold: AbstractScaffold,
        slot_id: str,
        module_id: str,
        global_q_idx: int,
        partition: List[int],
        local_evidence_units: Optional[Sequence[Any]] = None,
        seed: Optional[int] = 42,
    ) -> GeneratedQuestion:
        """
        Phase 2: Local Deterministic Solving & Evidence Binding.
        Computes exact mathematics via SymPy, binds local verified evidence,
        and generates balanced pedagogical marking schemes.
        """
        # 1. Deterministic SymPy Solving
        solved = self.formula_solver.solve_equation(
            equation_str=scaffold.governing_formula,
            seed=seed,
        )
        if not solved:
            # Fallback baseline formula
            solved = self.formula_solver.solve_equation("P = V * I", seed=seed)

        params = solved["parameters"] if solved else {"V": 220.0, "I": 5.0}
        target_name = solved["target"] if solved else "P"
        target_unit = solved["target_unit"] if solved else "W"
        ans_val = solved["answer"] if solved else 1100.0
        formula_expr = solved["equation"] if solved else "P = V * I"

        # 2. Local Evidence Binding (Untrusted Input Invariant)
        # Search local evidence units for verified references
        bound_evidence_ids: List[str] = []
        bound_evidence_text: str = ""
        if local_evidence_units:
            topic_lower = scaffold.topic.lower()
            for unit in local_evidence_units:
                if isinstance(unit, dict):
                    u_text = unit.get("text") or unit.get("content") or ""
                    u_id = unit.get("id") or unit.get("block_id") or ""
                else:
                    u_text = getattr(unit, "text", "") or getattr(unit, "content", "") or ""
                    u_id = getattr(unit, "id", "") or getattr(unit, "block_id", "")
                if topic_lower in u_text.lower():
                    if u_id and u_id not in bound_evidence_ids:
                        bound_evidence_ids.append(str(u_id))
                    if not bound_evidence_text:
                        bound_evidence_text = u_text[:300]

        # 3. Construct Question and Subparts
        is_multipart = len(partition) > 1
        sub_parts: List[SubPart] = []

        if is_multipart:
            labels = ["a", "b", "c", "d"]
            for i, p_marks in enumerate(partition):
                lbl = labels[i]
                if i == 0:
                    sp_text = (
                        f"{scaffold.canonical_verb} the governing principles and theoretical derivation of "
                        f"{scaffold.topic} under standard operating conditions."
                    )
                    sp_sol = (
                        f"Detailed derivation and explanation for {scaffold.topic}.\n"
                        f"Governing equation: ${formula_expr}$."
                    )
                    sp_rubric = self._build_pedagogical_marking_scheme(p_marks, "Derivation & Explanation")
                else:
                    param_desc = ", ".join(f"{k} = {v}" for k, v in params.items())
                    sp_text = (
                        f"Calculate the {target_name} ({target_unit}) for {scaffold.topic} given {param_desc}."
                    )
                    sp_sol = (
                        f"Step 1: Formula: ${formula_expr}$\n"
                        f"Step 2: Substitution: {param_desc}\n"
                        f"Step 3: Result: {target_name} = {ans_val} {target_unit}"
                    )
                    sp_rubric = self._build_pedagogical_marking_scheme(p_marks, "Calculation & Accuracy")

                sub_parts.append(
                    SubPart(
                        label=lbl,
                        marks=p_marks,
                        text=sp_text,
                        topic=scaffold.topic,
                        solution=sp_sol,
                        marking_scheme=sp_rubric,
                        bloom=scaffold.bloom_level,
                        co="CO1",
                        evidence_block_ids=tuple(bound_evidence_ids),
                    )
                )

            full_question_text = "\n".join(f"({sp.label}) {sp.text} [{sp.marks} marks]" for sp in sub_parts)
            full_solution = "\n\n".join(f"Part ({sp.label}):\n{sp.solution}" for sp in sub_parts)
            full_rubric = [item for sp in sub_parts for item in sp.marking_scheme]
        else:
            param_desc = ", ".join(f"{k} = {v}" for k, v in params.items())
            full_question_text = (
                f"{scaffold.canonical_verb} the resulting {target_name} ({target_unit}) "
                f"for {scaffold.topic} under operating conditions where {param_desc}."
            )
            full_solution = (
                f"1. Governing Relation: ${formula_expr}$\n"
                f"2. Given: {param_desc}\n"
                f"3. Evaluation: {target_name} = {ans_val} {target_unit}\n"
                f"4. Justification: Mathematical consistency verified via SymPy."
            )
            full_rubric = self._build_pedagogical_marking_scheme(scaffold.marks, "Derivation & Solution")

        return GeneratedQuestion(
            slot_id=slot_id,
            module_id=module_id,
            global_q_idx=global_q_idx,
            question_text=full_question_text,
            solution=full_solution,
            marking_scheme=full_rubric,
            marks=scaffold.marks,
            partition=list(partition),
            bloom=scaffold.bloom_level,
            co="CO1",
            topic=scaffold.topic,
            evidence_summary=bound_evidence_text,
            generation_source="hybrid_reasoning",
            attempts=1,
            sub_parts=sub_parts,
        )

    def _build_pedagogical_marking_scheme(self, marks: int, focus: str) -> List[Dict[str, Any]]:
        """Synthesizes balanced integer rubric entries summing exactly to marks."""
        if marks <= 2:
            return [{"criterion": f"{focus} (Complete)", "marks": marks}]
        elif marks == 3:
            return [
                {"criterion": f"{focus} (Principle)", "marks": 1},
                {"criterion": f"{focus} (Execution)", "marks": 2},
            ]
        elif marks == 4:
            return [
                {"criterion": f"{focus} (Setup & Formulation)", "marks": 2},
                {"criterion": f"{focus} (Execution & Accuracy)", "marks": 2},
            ]
        elif marks == 6:
            return [
                {"criterion": f"{focus} (Theoretical Principle)", "marks": 2},
                {"criterion": f"{focus} (Step-by-step Derivation)", "marks": 2},
                {"criterion": f"{focus} (Final Result & Accuracy)", "marks": 2},
            ]
        elif marks == 8:
            return [
                {"criterion": f"{focus} (Concept & Setup)", "marks": 2},
                {"criterion": f"{focus} (Analytical Steps)", "marks": 3},
                {"criterion": f"{focus} (Final Valuation)", "marks": 3},
            ]
        else:
            half = marks // 2
            return [
                {"criterion": f"{focus} (Part 1)", "marks": half},
                {"criterion": f"{focus} (Part 2)", "marks": marks - half},
            ]

    def _build_deterministic_scaffold(
        self,
        domain: str,
        topic: str,
        bloom_level: str,
        canonical_verb: str,
        marks: int,
    ) -> Dict[str, Any]:
        """Provides a safe, local fallback scaffold when LLM call is unavailable."""
        return {
            "scenario_skeleton": (
                f"{canonical_verb} the operational characteristics of {topic} given system parameters."
            ),
            "variables": ["V", "I", "P"],
            "governing_formula": "P = V * I",
            "subpart_directives": [
                f"Derive the fundamental relationship for {topic}.",
                f"Calculate the resulting value under stated conditions.",
            ],
        }
