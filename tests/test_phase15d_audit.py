"""Phase 15D Audit & Regression Tests: Source Feasibility & Fail-Closed Propagation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.agents.contracts import AgentContext
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.planning_agent import PlanningAgent, _supports_l3_application
from backend.assessment.registry import resolve_blueprint
from backend.diagnostics.run_diagnostics import append_regeneration_diagnostic, persist_run_diagnostics
from backend.extraction.artifact import DocumentArtifact, TextBlock
from backend.extraction.extractor import extract_document

BAD402_PDF = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\uploads\f7b048af-851\original.pdf")
BAD402_CACHE = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\derived")


def _bad402_plan_result():
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    art = extract_document(BAD402_PDF, cache_root=BAD402_CACHE)
    ctx = AgentContext(request={"subject": "Artificial Intelligence", "course_code": "BAD402"}, blueprint=cfg, artifact=art, marks_split=splits)
    return ctx, PlanningAgent().run(ctx)


# 1. Module 2 historical narrative does NOT qualify as L3 application evidence
def test_01_bad402_module2_historical_narrative_rejected_for_l3() -> None:
    _, res = _bad402_plan_result()
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.planning_insufficient is True
    assert "module_2_Q4(a)" in res.telemetry["insufficient_l3_evidence_slots"]


# 2. Module 3 source is independently assessed and qualifies via PEAS / agent function
def test_02_bad402_module3_peas_and_agent_function_qualifies_for_l3() -> None:
    _, res = _bad402_plan_result()
    q5 = [p for p in res.payload if p.slot_id == "module_3_Q5"][0]
    assert q5.planning_insufficient is False
    assert "module_3_Q5(a)" not in res.telemetry["insufficient_l3_evidence_slots"]


# 3. Genuine quantitative application evidence qualifies
def test_03_quantitative_application_evidence_qualifies() -> None:
    ev = ("Satellite orbital period is given by T = 2 * pi * a^(3/2) / sqrt(mu) for a = 42164 km.",)
    assert _supports_l3_application("Orbital Period", ev) is True


# 4. Genuine procedural/conceptual application qualifies without numerical values
def test_04_procedural_peas_application_qualifies_without_numbers() -> None:
    ev = ("To design an agent, specify the PEAS description (Performance, Environment, Actuators, Sensors).",)
    assert _supports_l3_application("PEAS Description", ev) is True


# 5. Insufficient evidence preserves original Bloom level (L3) and CO (CO2)
def test_05_insufficient_evidence_preserves_bloom_and_co() -> None:
    _, res = _bad402_plan_result()
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.bloom == "L3"
    assert q4.co == "CO2"
    assert all(sp.bloom == "L3" and sp.co == "CO2" for sp in q4.sub_part_plans)


# 6-10: End-to-end fail-closed propagation across Orchestrator, Normalizer, Diagnostics, Regenerate, and Export
def test_06_to_10_fail_closed_propagation_end_to_end(tmp_path: Path, monkeypatch: Any) -> None:
    import backend.app as app_mod

    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb1", text="Intelligent Agents Overview", page=1, block_role="HEADING"),
        TextBlock(id="tb2", text="An agent perceives its environment through sensors and acts through actuators.", page=1, block_role="BODY"),
        TextBlock(id="tb3", text="A dose of reality (1966-1973)", page=2, block_role="HEADING"),
        TextBlock(id="tb4", text="The period from 1966 to 1973 faced early AI setbacks.", page=2, block_role="BODY"),
        TextBlock(id="tb5", text="PEAS Description of Automated Taxi", page=3, block_role="HEADING"),
        TextBlock(id="tb6", text="Specify the PEAS description and agent function mapping percept sequence to action.", page=3, block_role="BODY"),
        TextBlock(id="tb7", text="Constraint Satisfaction Problems", page=4, block_role="HEADING"),
        TextBlock(id="tb8", text="Backtracking search assigns variables while checking consistency constraints.", page=4, block_role="BODY"),
        TextBlock(id="tb9", text="Propositional Logic Inference", page=5, block_role="HEADING"),
        TextBlock(id="tb10", text="Resolution algorithm derives clauses using modus ponens and unification.", page=5, block_role="BODY"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI", "course_code": "BAD402"}, blueprint=cfg, artifact=art, marks_split=splits)

    class _MockClient:
        calls = 0

        def call(self, prompt: str, **kwargs: Any) -> str:
            self.calls += 1
            if "1966" in prompt and "L3-level" in prompt:
                raise AssertionError("LLM must NOT be called for planning_insufficient slot")
            if "Audit these exam questions" in prompt:
                return json.dumps({"verdicts": [{"slot_id": f"module_{(i//2)+1}_Q{i+1}", "verdict": "pass"} for i in range(10)]})
            return json.dumps({
                "text": f"Explain AI concept {self.calls} in engineering systems.",
                "solution": "Detailed solution.",
                "marking_scheme": [{"criterion": "Core", "marks": 6 if "(a)" in prompt else 4}],
            })

    res = AgentOrchestrator(api_client=_MockClient()).run(ctx)

    # 6. Distinguishable from ordinary LLM failure
    q4_fails = [f for f in ctx.writing_failures if f.slot_id == "module_2_Q4"]
    assert len(q4_fails) == 1
    assert q4_fails[0].failure_code == "INSUFFICIENT_L3_EVIDENCE"

    # 7. Required-slot accounting incomplete & normalizer accounts for slot
    assert res.paper_status == "BLOCKED"
    assert res.qa_report.validated_slots < res.qa_report.planned_slots
    assert "MISSING_EXPECTED_SLOT:module_2_Q4" in res.qa_report.blocked_reasons
    assert ctx.telemetry["normalization"]["slot_accounting"]["module_2_Q4"] == "GENERATION_FAILED"

    # 8. Diagnostics preserve failure classification & provenance
    diag_path, err = persist_run_diagnostics("paper_15d_test", ctx, res, export_decision={"export_eligible": False}, runs_dir=tmp_path)
    assert err is None
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert any(wf["slot_id"] == "module_2_Q4" and wf["failure_code"] == "INSUFFICIENT_L3_EVIDENCE" for wf in diag["writing_failures"])

    # 9 & 10. Regeneration cannot bypass planning insufficiency & Export remains HTTP 403
    pid = "paper_15d_test"
    app_mod._PAPER_STORE[pid] = {"request": dict(ctx.request), "spec": cfg.spec, "context": ctx}
    app_mod._EXPORT_REGISTRY[pid] = {"digest": "x", "export_eligible": False, "blocked_reasons": res.qa_report.blocked_reasons}
    monkeypatch.setattr(app_mod, "_get_api_client", lambda: _MockClient())
    monkeypatch.setattr(app_mod, "append_regeneration_diagnostic", lambda p_id, rec: append_regeneration_diagnostic(p_id, rec, runs_dir=tmp_path))
    try:
        client = app_mod.app.test_client()
        regen_resp = client.post("/api/regenerate-slot", json={"paper_id": pid, "slot_id": "module_2_Q4"})
        assert regen_resp.status_code == 422
        assert regen_resp.get_json()["failure_code"] == "INSUFFICIENT_L3_EVIDENCE"

        diag2 = json.loads((tmp_path / f"{pid}.json").read_text(encoding="utf-8"))
        assert diag2["regeneration_attempts"][0]["rejection_stage"] == "PLANNING_EVIDENCE_INSUFFICIENCY"
        assert diag2["regeneration_attempts"][0]["llm_reached"] is False

        exp_resp = client.post("/api/download/pdf", json={"paper_id": pid})
        assert exp_resp.status_code == 403
    finally:
        app_mod._PAPER_STORE.pop(pid, None)
        app_mod._EXPORT_REGISTRY.pop(pid, None)
