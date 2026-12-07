"""Phase 15C Focused Tests: L3 Evidence Sufficiency & Fail-Closed Planning."""

from __future__ import annotations

import json
from typing import Any

from backend.agents.contracts import AgentContext
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.planning_agent import PlanningAgent, _supports_l3_application
from backend.assessment.registry import resolve_blueprint
from backend.extraction.artifact import DocumentArtifact, TextBlock


# 1. Historical text with generic 'machine' / 'computational' / 'period' does NOT qualify for L3
def test_01_historical_generic_machine_and_period_words_rejected_for_l3() -> None:
    ev = (
        "The period from 1966 to 1973 in AI is called A Dose of Reality. Researchers saw early machines and computational limits.",
    )
    assert _supports_l3_application("A dose of reality (1966-1973)", ev) is False
    assert _supports_l3_application("History of Artificial Intelligence", ev) is False


# 2. Genuine technical application topic with adequate evidence remains eligible for L3
def test_02_genuine_technical_application_topic_eligible() -> None:
    ev = ("Orbital velocity in an elliptical orbit is given by v = sqrt(mu * (2/r - 1/a)) where r = 7000 km.",)
    assert _supports_l3_application("Elliptical Orbit Velocity", ev) is True


# 3. Numerical calculation requires source-grounded parameters or relationships
def test_03_numerical_calculation_requires_source_grounded_params() -> None:
    vague_ev = ("Satellite communication links operate over long distances between Earth and space.",)
    assert _supports_l3_application("Satellite Link", vague_ev) is False
    grounded_ev = ("Link carrier-to-noise ratio is computed as C/N = EIRP - L_s + G/T - k - B in dB.",)
    assert _supports_l3_application("Link Budget Calculation", grounded_ev) is True


# 4. Procedural/conceptual application qualifies without numerical values when evidence supports it
def test_04_procedural_application_qualifies_without_numbers() -> None:
    proc_ev = ("A* search algorithm expands nodes by minimizing path cost using heuristic evaluation.",)
    assert _supports_l3_application("A* Search", proc_ev) is True


# 5. Sparse module with no suitable L3 evidence produces explicit planning_insufficient
def test_05_sparse_module_without_l3_evidence_sets_planning_insufficient() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb1", text="AI History Overview", page=1, block_role="HEADING"),
        TextBlock(id="tb2", text="The period from 1952 to 1969 was marked by early enthusiasm.", page=2, block_role="BODY"),
        TextBlock(id="tb3", text="A dose of reality (1966-1973)", page=2, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.planning_insufficient is True
    assert q4.planning_failure_detail is not None
    assert "module_2_Q4(a)" in res.telemetry["insufficient_l3_evidence_slots"]


# 6. System never silently downgrades Bloom or changes CO
def test_06_no_bloom_or_co_downgrade_on_insufficient_l3() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb1", text="A dose of reality (1966-1973)", page=2, block_role="HEADING"),
        TextBlock(id="tb2", text="The period from 1966 to 1973 saw limited early progress.", page=2, block_role="BODY"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.bloom == "L3"
    assert q4.co == "CO2"
    assert all(sp.bloom == "L3" and sp.co == "CO2" for sp in q4.sub_part_plans)


# 7. Evidence IDs and source provenance remain intact even on insufficient slots
def test_07_evidence_provenance_preserved_on_insufficient_slot() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb_hist", text="The period from 1966 to 1973 was called A Dose of Reality in AI.", page=2, block_role="BODY"),
        TextBlock(id="tb_h2", text="A dose of reality (1966-1973)", page=2, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert any("A Dose of Reality" in ev for ev in q4.sub_part_plans[0].evidence_texts)


# 8. Insufficient planning slot cannot proceed to WritingAgent LLM and fails closed in AgentOrchestrator
def test_08_insufficient_planning_slot_fails_closed_in_orchestrator() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    # Module 2 (page 2) has ONLY historical narrative; all other modules have clean algorithmic/technical text
    blocks = [
        TextBlock(id="tb1", text="Intelligent Agents Overview", page=1, block_role="HEADING"),
        TextBlock(id="tb2", text="An agent perceives its environment through sensors and acts through actuators.", page=1, block_role="BODY"),
        TextBlock(id="tb3", text="A dose of reality (1966-1973)", page=2, block_role="HEADING"),
        TextBlock(id="tb4", text="The period from 1966 to 1973 faced early AI setbacks and hardware limits.", page=2, block_role="BODY"),
        TextBlock(id="tb5", text="Heuristic Search Algorithms", page=3, block_role="HEADING"),
        TextBlock(id="tb6", text="A* search algorithm computes f(n) = g(n) + h(n) to find optimal paths.", page=3, block_role="BODY"),
        TextBlock(id="tb7", text="Constraint Satisfaction Problems", page=4, block_role="HEADING"),
        TextBlock(id="tb8", text="Backtracking search assigns variables while checking consistency constraints.", page=4, block_role="BODY"),
        TextBlock(id="tb9", text="Propositional Logic Inference", page=5, block_role="HEADING"),
        TextBlock(id="tb10", text="Resolution algorithm derives clauses using modus ponens and unification.", page=5, block_role="BODY"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI"}, blueprint=cfg, artifact=art, marks_split=splits)

    class _MinimalClient:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, prompt: str, **kwargs: Any) -> str:
            self.calls += 1
            if "1966" in prompt and "L3-level" in prompt:
                raise AssertionError("WritingAgent must NOT call LLM for planning_insufficient L3 slot!")
            if "Audit these exam questions" in prompt:
                return json.dumps({"verdicts": [{"slot_id": f"module_{(i//2)+1}_Q{i+1}", "verdict": "pass"} for i in range(10)]})
            return json.dumps({
                "text": f"Explain AI concept {self.calls} in engineering systems.",
                "solution": "Detailed step-by-step solution.",
                "marking_scheme": [{"criterion": "Core", "marks": 6 if "(a)" in prompt else 4}],
            })

    res = AgentOrchestrator(api_client=_MinimalClient()).run(ctx)
    assert res.paper_status == "BLOCKED"
    assert any(f.slot_id == "module_2_Q4" and f.failure_code == "INSUFFICIENT_L3_EVIDENCE" for f in ctx.writing_failures)
    assert ctx.telemetry["normalization"]["slot_accounting"]["module_2_Q4"] == "GENERATION_FAILED"
