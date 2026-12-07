"""Milestone 1 Core Unit & Integration Tests for AION_API_SIDE_APP."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))

from backend.agents.contracts import AgentContext, AuditReport, GeneratedQuestion, SlotVerdict, SubPart
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.refinement_agent import RefinementAgent
from backend.assessment.registry import resolve_blueprint
from backend.bloom.validator import evaluate_cognitive_demand, is_exact_slot_compliant, validate_singular_directive
from backend.export.export_gate import ExportGate, canonicalize_paper_payload
from backend.export.vtu_exporter import export_docx, export_pdf
from backend.extraction.artifact import DocumentArtifact, TextBlock
from backend.llm.api_client import APIClient, APIConfig, APIError, APITimeoutError


def test_api_client_missing_key_fails_closed():
    cfg = APIConfig(
        provider="nvidia_nim",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        vlm_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    )
    client = APIClient(config=cfg)
    with pytest.raises(APIError, match="API key missing"):
        client.call("Hello")


def test_api_client_timeout_retries_then_raises():
    import requests
    cfg = APIConfig(
        provider="nvidia_nim",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="test-key",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        vlm_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        timeout_sec=1,
        max_retries=1,
    )
    client = APIClient(config=cfg)
    client._session.post = MagicMock(side_effect=requests.Timeout("read timed out"))
    with pytest.raises(APITimeoutError, match="timed out"):
        client.call("Hello")
    assert client._session.post.call_count == 2


def test_blueprint_resolution_iat1_and_see():
    cfg_iat, splits_iat = resolve_blueprint("IAT1", "VTU_2022_NEP")
    assert cfg_iat.spec.max_marks == 50
    assert len(splits_iat) == 10
    assert all(sum(s) == 10 for s in splits_iat)

    cfg_see, splits_see = resolve_blueprint("SEE", "VTU_2022_NEP")
    assert cfg_see.spec.max_marks == 100
    assert len(splits_see) == 10
    assert all(sum(s) == 20 for s in splits_see)

    with pytest.raises(ValueError):
        resolve_blueprint("IAT1", "VTU_2022_NEP", marks_split=[[5, 4]] * 10)


def test_bloom_and_cognitive_demand_department_neutral():
    # Civil engineering L3, Mechanical L4, ECE L5, General L6
    assert is_exact_slot_compliant("Calculate the bending moment for a beam with load 20 kN.", "L3")[0]
    assert evaluate_cognitive_demand("Calculate the bending moment for a beam with load 20 kN.", "L3")[0] == "PASS"
    assert evaluate_cognitive_demand("Compare Otto and Diesel cycles with respect to thermal efficiency.", "L4")[0] == "PASS"
    assert evaluate_cognitive_demand("Evaluate link budget suitability against SNR and rainfall attenuation requirements.", "L5")[0] == "PASS"
    assert evaluate_cognitive_demand("Design a feedback controller satisfying stability and settling-time constraints.", "L6")[0] == "PASS"

    ok_dir, _ = validate_singular_directive("Apply Kepler law to determine the orbital period.")
    assert ok_dir is False


def test_refinement_timeout_preserves_original_and_visual_contract():
    sp = SubPart(
        label="a", marks=6, text="Explain orbital mechanics.", topic="Orbits",
        solution="Sol", marking_scheme=[{"criterion": "Core", "marks": 6}], bloom="L2", co="CO1",
    )
    gq = GeneratedQuestion(
        slot_id="module_1_Q1", module_idx=1, module_id="module_1", global_q_idx=1,
        marks=6, bloom="L2", co="CO1", topic="Orbits", sub_questions=[sp], references_image=True,
    )
    class TimeoutClient:
        def call(self, **kwargs):
            raise APITimeoutError("NIM timeout")

    ctx = AgentContext(
        request={}, blueprint=None, artifact=None, marks_split=[],
        questions=[gq],
        audit_report=AuditReport(verdicts=[SlotVerdict("module_1_Q1", "fail", "api", "OFF_TOPIC", "off topic")]),
    )
    res = RefinementAgent(api_client=TimeoutClient(), max_attempts=3).run(ctx)
    assert res.payload.unresolved_slots == ["module_1_Q1"]
    assert res.payload.outcomes[0].reason_out == "CALLER_TIMEOUT"
    assert ctx.questions[0].is_unresolved is True
    assert ctx.questions[0].references_image is True


def test_export_gate_accepts_both_sub_questions_and_subQuestions(tmp_path):
    paper_camel = {
        "paper_id": "p1",
        "status": "OK",
        "subject": "Thermodynamics",
        "exam_type": "IAT1",
        "modules": [
            {
                "module_index": 1,
                "questions": [
                    {
                        "question_number": 1,
                        "marks": 10,
                        "subQuestions": [
                            {"letter": "a", "marks": 6, "text": "Define entropy.", "co": "CO1", "bloom": "L1", "solution": "S1", "marking_scheme": [{"criterion": "Def", "marks": 6}]},
                            {"letter": "b", "marks": 4, "text": "Explain Carnot cycle.", "co": "CO1", "bloom": "L2", "solution": "S2", "marking_scheme": [{"criterion": "Exp", "marks": 4}]},
                        ],
                    }
                ],
            }
        ],
    }
    dec = ExportGate.evaluate_dict(paper_camel)
    assert dec.passed, dec.failures
    pdf_p = export_pdf(paper_camel, out_dir=tmp_path, filename="test.pdf")
    docx_p = export_docx(paper_camel, out_dir=tmp_path, filename="test.docx")
    assert pdf_p.exists() and pdf_p.stat().st_size > 1000
    assert docx_p.exists() and docx_p.stat().st_size > 1000


def test_end_to_end_orchestrator_with_mock_api():
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    topics = [
        "Kinematics", "Statics", "Dynamics", "Friction",
        "Thermodynamics", "Entropy", "Enthalpy", "Carnot Cycle",
        "Fluid Mechanics", "Bernoulli Theorem", "Viscosity", "Pipe Flow",
        "Heat Transfer", "Conduction", "Convection", "Radiation",
        "Control Systems", "Stability", "Feedback", "Bode Plots",
    ]
    blocks = [
        TextBlock(id=f"tb_{i}", text=topics[i], page=(i // 4) + 1, block_role="HEADING")
        for i in range(len(topics))
    ]
    artifact = DocumentArtifact(source_pdf_sha256="abc", source_pdf_path="dummy.pdf", page_count=5, text_blocks=blocks, figures=[])

    class MockAPIClient:
        _call_idx = 0
        _domains = [
            "aerospace", "marine", "automotive", "robotics", "avionics",
            "biomedical", "photonics", "cryogenic", "acoustic", "hydraulic",
            "magnetic", "seismic", "orbital", "subsea", "turbine",
            "ceramic", "composite", "polymer", "quantum", "nuclear",
            "geothermal", "pneumatic", "optical", "microgrid", "satellite",
        ]

        def call(self, prompt, schema=None, image_path=None, seed=None, temperature=None):
            if "Audit these exam questions" in prompt:
                return json.dumps({
                    "verdicts": [{"slot_id": f"module_{(i // 2) + 1}_Q{i + 1}", "verdict": "pass"} for i in range(10)]
                })
            domain = self._domains[self._call_idx % len(self._domains)]
            self._call_idx += 1
            topic_line = [ln for ln in prompt.splitlines() if ln.startswith("Topic:")][0].split(":", 1)[1].strip()
            is_a = "(a)" in prompt
            if "L1-level" in prompt:
                txt = (
                    f"Define {topic_line} in fundamental {domain} terms."
                    if is_a
                    else f"List the primary physical units governing {domain} {topic_line}."
                )
            elif "L2-level" in prompt:
                txt = (
                    f"Explain {topic_line} behavior in practical {domain} systems."
                    if is_a
                    else f"Illustrate how {topic_line} governs steady-state {domain} operation."
                )
            elif "L3-level" in prompt:
                txt = (
                    f"Calculate {topic_line} response for {domain} load 10 and rate 2."
                    if is_a
                    else f"Solve the {domain} {topic_line} equation for a 5-step load."
                )
            elif "L4-level" in prompt:
                txt = (
                    f"Compare {topic_line} efficiency against alternative {domain} configurations."
                    if is_a
                    else f"Analyze structural relationships and {domain} trade-offs in {topic_line}."
                )
            elif "L5-level" in prompt:
                txt = (
                    f"Evaluate {topic_line} suitability against {domain} reliability criteria."
                    if is_a
                    else f"Justify whether {topic_line} satisfies {domain} safety requirements."
                )
            else:
                txt = (
                    f"Design a {domain} {topic_line} architecture satisfying latency constraints."
                    if is_a
                    else f"Formulate an end-to-end {domain} {topic_line} controller for noisy plants."
                )
            m_val = 6 if "(a)" in prompt else 4
            return json.dumps({
                "text": txt,
                "solution": "Complete step-by-step model answer.",
                "marking_scheme": [{"criterion": "Correct derivation", "marks": m_val}],
            })

    ctx = AgentContext(request={"subject": "Engineering Mechanics", "include_visuals": False}, blueprint=cfg, artifact=artifact, marks_split=splits)
    res = AgentOrchestrator(api_client=MockAPIClient()).run(ctx)
    assert res.success is True
    assert res.paper_status == "OK"
    assert res.qa_report.planned_slots == 10
    assert res.qa_report.validated_slots == 10
    assert len(res.questions) == 10
