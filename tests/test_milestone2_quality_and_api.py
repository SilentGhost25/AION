"""Milestone 2 Regression Tests: Deduplication, Math Rendering, and Slot Regeneration."""

import json
import sys
from pathlib import Path

import fitz
import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))

import backend.app as app_mod
from backend.agents.checking_agent import CheckingAgent
from backend.agents.contracts import AgentContext, GeneratedQuestion, SubPart
from backend.agents.dedup import audit_paper_duplicates, is_semantic_duplicate
from backend.assessment.registry import resolve_blueprint
from backend.export.math_norm import normalize_math_text, render_math_for_reportlab
from backend.export.vtu_exporter import export_docx, export_pdf
from backend.extraction.artifact import DocumentArtifact, TextBlock


def test_task1_exact_and_paraphrased_duplicate_siblings_detected():
    t1 = "Analyse the relationship between Earth's rotation and the westward shift of successive ground tracks."
    t_exact = "Analyse the relationship between Earth's rotation and the westward shift of successive ground tracks."
    t_para = "Analyse the relationship between Earth's rotation and westward shift of successive ground track intervals."

    assert is_semantic_duplicate(t_exact, [t1])[0] is True
    assert is_semantic_duplicate(t_para, [t1])[0] is True


def test_task1_same_topic_different_cognitive_task_allowed():
    t_l1 = "Define Kepler's third law for orbital motion."
    t_l3 = "Calculate the orbital period for semi-major axis 42164 km using Kepler's third law given mu = 398600."
    assert is_semantic_duplicate(t_l3, [t_l1])[0] is False


def test_task1_cross_question_duplication_blocked_by_checking_agent():
    sp1 = SubPart("a", 10, "Explain the vis-viva equation for elliptical satellite orbits.", "Orbits", "Sol", [{"criterion": "C", "marks": 10}], "L2", "CO1")
    sp2 = SubPart("a", 10, "Explain the vis-viva equation for elliptical satellite orbits.", "Orbits", "Sol", [{"criterion": "C", "marks": 10}], "L2", "CO2")
    q1 = GeneratedQuestion("module_1_Q1", 1, "module_1", 1, 10, "L2", "CO1", "Orbits", [sp1])
    q2 = GeneratedQuestion("module_2_Q2", 2, "module_2", 2, 10, "L2", "CO2", "Orbits", [sp2])
    defects = audit_paper_duplicates([q1, q2])
    assert any(d.startswith("CROSS_SLOT_DUPLICATE:") for d in defects)


def test_task2_math_normalization_and_pdf_docx_rendering(tmp_path):
    raw = r"Calculate velocity for \mu = 3.986 \times 10^{14} m^3/s^2 and point A\u2032 with \frac{v_0}{2}."
    norm = normalize_math_text(raw)
    assert "A′" in norm
    assert "\\u2032" not in norm

    rl = render_math_for_reportlab(raw)
    assert "μ" in rl
    assert "×" in rl
    assert "A′" in rl
    assert "<super>14</super>" in rl
    assert "<sub>0</sub>" in rl
    assert "\\mu" not in rl
    assert "\\times" not in rl

    paper = {
        "paper_id": "math_test",
        "status": "OK",
        "subject": "Orbital Mechanics",
        "exam_type": "IAT1",
        "modules": [{
            "module_index": 1,
            "questions": [{
                "question_number": 1,
                "marks": 10,
                "sub_questions": [{
                    "letter": "a", "marks": 10, "co": "CO1", "bloom": "L3",
                    "text": raw,
                    "solution": r"Result: \Delta v = 2.5 \times 10^3 m/s at A\u2032.",
                    "marking_scheme": [{"criterion": "Formula", "marks": 10}],
                }],
            }],
        }],
    }
    pdf_p = export_pdf(paper, out_dir=tmp_path, filename="math.pdf")
    docx_p = export_docx(paper, out_dir=tmp_path, filename="math.docx")
    assert pdf_p.exists() and docx_p.exists()

    doc = fitz.open(str(pdf_p))
    extracted = "\n".join(page.get_text() for page in doc)
    doc.close()
    assert "μ" in extracted
    assert "×" in extracted
    assert "A′" in extracted
    assert "\\mu" not in extracted
    assert "\\times" not in extracted
    assert "\\u2032" not in extracted


def test_task3_slot_regeneration_preserves_unaffected_and_handles_failure(monkeypatch):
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
    artifact = DocumentArtifact("sha", "dummy.pdf", 5, blocks, [])

    class MockClient:
        fail_regen = False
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
                return json.dumps({"verdicts": [{"slot_id": f"module_{(i//2)+1}_Q{i+1}", "verdict": "pass"} for i in range(10)]})
            if MockClient.fail_regen and seed and seed >= 100:
                return "not valid json"
            domain = self._domains[self._call_idx % len(self._domains)]
            self._call_idx += 1
            is_regen = bool(seed and seed >= 100)
            tag = "REGENERATED" if is_regen else "INITIAL"
            tline = [ln for ln in prompt.splitlines() if ln.startswith("Topic:")][0].split(":", 1)[1].strip()
            is_a = "(a)" in prompt
            if "L1-level" in prompt:
                txt = (
                    f"Define {tag} {domain} {tline} terminology."
                    if is_a
                    else f"List the {tag} {domain} physical quantities of {tline}."
                )
            elif "L2-level" in prompt:
                if is_regen:
                    txt = (
                        f"Summarize {tag} {tline} mechanisms in modern {domain} actuators."
                        if is_a
                        else f"Describe how {tag} {tline} behaves under {domain} shock loading."
                    )
                else:
                    txt = (
                        f"Explain {tag} {tline} principles in practical {domain} systems."
                        if is_a
                        else f"Illustrate how {tag} {tline} operates under {domain} boundary conditions."
                    )
            elif "L3-level" in prompt:
                txt = (
                    f"Calculate {tag} {domain} {tline} response given 10 units and rate 2."
                    if is_a
                    else f"Solve the {tag} {domain} {tline} equation for a 5-stage load."
                )
            elif "L4-level" in prompt:
                txt = (
                    f"Compare {tag} {tline} efficiency against {domain} baseline configurations."
                    if is_a
                    else f"Analyze structural relationships and {domain} trade-offs in {tag} {tline}."
                )
            elif "L5-level" in prompt:
                txt = (
                    f"Evaluate {tag} {tline} suitability against {domain} reliability criteria."
                    if is_a
                    else f"Justify whether {tag} {tline} meets {domain} safety requirements."
                )
            else:
                txt = (
                    f"Design a {tag} {domain} {tline} architecture satisfying latency constraints."
                    if is_a
                    else f"Formulate a {tag} {domain} {tline} controller topology for noisy plants."
                )
            m_val = 6 if "(a)" in prompt else 4
            return json.dumps({"text": txt, "solution": "Model answer", "marking_scheme": [{"criterion": "C", "marks": m_val}]})

    monkeypatch.setattr(app_mod, "APIClient", MockClient)
    monkeypatch.setattr(app_mod, "extract_document", lambda *a, **kw: artifact)

    dummy_pdf = APP_ROOT / "workspace" / "dummy_m2.pdf"
    dummy_pdf.parent.mkdir(parents=True, exist_ok=True)
    dummy_pdf.write_bytes(b"%PDF-1.4\n")

    client = app_mod.app.test_client()
    gen_resp = client.post("/api/generate", json={"file_path": str(dummy_pdf), "subject": "Test Subject", "exam_type": "IAT1", "include_visuals": False})
    assert gen_resp.status_code == 200
    gen_data = gen_resp.get_json()
    pid = gen_data["paper_id"]
    orig_q1_text = gen_data["paper"]["modules"][0]["questions"][0]["sub_questions"][0]["text"]

    # Successful slot regeneration on Q2
    regen_ok = client.post("/api/regenerate-slot", json={"paper_id": pid, "question_number": 2, "seed": 101})
    assert regen_ok.status_code == 200
    regen_data = regen_ok.get_json()
    assert regen_data["paper"]["modules"][0]["questions"][0]["sub_questions"][0]["text"] == orig_q1_text
    assert "REGENERATED" in regen_data["paper"]["modules"][0]["questions"][1]["sub_questions"][0]["text"]

    # Failed slot regeneration preserves previous valid Q2
    prev_q2_text = regen_data["paper"]["modules"][0]["questions"][1]["sub_questions"][0]["text"]
    MockClient.fail_regen = True
    regen_fail = client.post("/api/regenerate-slot", json={"paper_id": pid, "question_number": 2, "seed": 105})
    assert regen_fail.status_code == 422
    assert "original question preserved" in regen_fail.get_json()["error"]
    assert app_mod._PAPER_STORE[pid]["context"].questions[1].sub_questions[0].text == prev_q2_text

    # Controlled defective-slot regeneration: intentionally corrupt Q2, regenerate, and verify full recovery
    MockClient.fail_regen = False
    stored_ctx = app_mod._PAPER_STORE[pid]["context"]
    q2_orig_meta = (stored_ctx.questions[1].marks, stored_ctx.questions[1].bloom, stored_ctx.questions[1].topic)
    unaffected_before = {
        q.slot_id: [sp.text for sp in q.sub_questions]
        for q in stored_ctx.questions
        if q.global_q_idx != 2
    }
    defective_text = "Explain defective placeholder duplicate topic."
    stored_ctx.questions[1].is_unresolved = True
    stored_ctx.questions[1].sub_questions[0].text = defective_text
    stored_ctx.questions[1].sub_questions[1].text = defective_text

    regen_repair = client.post("/api/regenerate-slot", json={"paper_id": pid, "question_number": 2, "seed": 202})
    assert regen_repair.status_code == 200
    repair_data = regen_repair.get_json()
    assert repair_data["paper_status"] == "OK"
    assert repair_data["qa_report"]["status"] == "OK"
    repaired_q2 = repair_data["paper"]["modules"][0]["questions"][1]
    assert repaired_q2["sub_questions"][0]["text"] != defective_text
    assert repaired_q2["sub_questions"][0]["text"] != repaired_q2["sub_questions"][1]["text"]
    assert repaired_q2["marks"] == q2_orig_meta[0]
    assert [sp["marks"] for sp in repaired_q2["sub_questions"]] == [6, 4]
    assert repaired_q2["bloom"] == q2_orig_meta[1]
    assert repaired_q2["topic"] == q2_orig_meta[2]
    unaffected_after = {
        q.slot_id: [sp.text for sp in q.sub_questions]
        for q in app_mod._PAPER_STORE[pid]["context"].questions
        if q.global_q_idx != 2
    }
    assert unaffected_after == unaffected_before


def test_figure_url_mapping_and_serving(tmp_path, monkeypatch):
    from backend import app as app_mod
    from backend.agents.contracts import SubPart

    doc_hash = "deadbeef12345678"
    cache_root = tmp_path / "derived"
    fig_dir = cache_root / doc_hash / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_file = fig_dir / "fig_p2_1.jpeg"
    fig_file.write_bytes(b"\xff\xd8\xff\xe0MOCKJPEG")

    monkeypatch.setattr(app_mod, "_CACHE", cache_root)
    sp = SubPart(
        label="a", marks=6, text="With reference to the given diagram, explain orbits.",
        topic="Orbits", solution="Sol", marking_scheme=[{"criterion": "C", "marks": 6}],
        bloom="L2", co="CO1", figure_id="fig_p2_1", image_path=str(fig_file),
    )
    d = sp.to_dict()
    assert d["image_url"] == f"/api/figures/{doc_hash}/fig_p2_1.jpeg"

    client = app_mod.app.test_client()
    ok = client.get(d["image_url"])
    assert ok.status_code == 200
    assert ok.data == b"\xff\xd8\xff\xe0MOCKJPEG"
    bad = client.get("/api/figures/deadbeef12345678/missing.jpeg")
    assert bad.status_code == 404


def test_figure_endpoint_security_rejects_traversal_and_arbitrary_files(tmp_path, monkeypatch):
    from backend import app as app_mod

    doc_hash = "deadbeef12345678"
    cache_root = tmp_path / "derived"
    doc_dir = cache_root / doc_hash
    fig_dir = doc_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "ok.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (fig_dir / "notes.txt").write_text("not an image", encoding="utf-8")
    (doc_dir / "artifact.json").write_text('{"secret": 1}', encoding="utf-8")
    (tmp_path / "outside.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(app_mod, "_CACHE", cache_root)
    client = app_mod.app.test_client()

    # Valid figure works
    assert client.get(f"/api/figures/{doc_hash}/ok.png").status_code == 200
    # Path traversal & encoded traversal rejected
    for bad_url in [
        f"/api/figures/{doc_hash}/../artifact.json",
        f"/api/figures/{doc_hash}/..%2fartifact.json",
        f"/api/figures/{doc_hash}/..%5cartifact.json",
        "/api/figures/..%2foutside/ok.png",
        "/api/figures/not_hex_hash/ok.png",
        f"/api/figures/{doc_hash}/notes.txt",
        f"/api/figures/{doc_hash}/artifact.json",
        "/api/figures/abcdef0123456789/ok.png",
    ]:
        resp = client.get(bad_url)
        assert resp.status_code in (400, 404), f"Expected 400/404 for {bad_url}, got {resp.status_code}"
