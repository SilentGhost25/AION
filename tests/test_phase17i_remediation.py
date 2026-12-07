"""Phase 17J — Workstream C Regression Tests (L3 Writing Compliance)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.agents.contracts import SubPartPlan
from backend.agents.writing_agent import WritingAgent, _build_subpart_prompt
from backend.bloom.validator import is_exact_slot_compliant


def test_c1_l3_prompt_removes_preamble_opener_examples():
    sp_plan = SubPartPlan(
        label="b",
        marks=6,
        bloom="L3",
        co="CO3",
        topic="Orbital Maneuvers",
        evidence_texts=("Problem 3.4: A satellite moves in an elliptical orbit.",),
        evidence_block_ids=(("tb_699",),),
    )
    prompt = _build_subpart_prompt(sp_plan, subject="Satellite Communication")
    assert "Consider a hypothetical" not in prompt
    assert "Given the following supplied values" not in prompt
    assert "NEVER start the question with 'Consider', 'Given'" in prompt
    assert "Calculate the eccentricity" in prompt


def test_c2_l3_bloom_validator_still_rejects_scenario_first_preambles():
    for bad_q in (
        "Consider a satellite in an elliptical Earth orbit with apogee distance 15 000 km and perigee 7000 km.",
        "Given a vacuum-cleaner agent with two locations A and B the percept sequence is A-Dirty.",
        "A satellite moves in an elliptical orbit with apogee and perigee distances of 15 000 km and 7000 km.",
    ):
        ok, msg = is_exact_slot_compliant(bad_q, "L3")
        assert ok is False
        assert "expected L3" in msg


def test_c3_l3_valid_imperative_with_scenario_accepted_and_metadata_preserved():
    class _RetryToValidL3Client:
        def __init__(self):
            self.prompts = []

        def call(self, prompt, **kwargs):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return json.dumps({
                    "text": "Consider a satellite in an elliptical orbit with apogee 15 000 km and perigee 7000 km. Calculate its eccentricity.",
                    "solution": "e = (ra - rp) / (ra + rp) = 8000 / 22000 = 0.3636.",
                    "marking_scheme": [{"criterion": "Formula and substitution", "marks": 3}, {"criterion": "Eccentricity result", "marks": 3}],
                })
            return json.dumps({
                "text": "Calculate the eccentricity of a hypothetical elliptical satellite orbit having apogee distance 15 000 km and perigee distance 7000 km.",
                "solution": "e = (ra - rp) / (ra + rp) = 8000 / 22000 = 0.3636.",
                "marking_scheme": [{"criterion": "Formula and substitution", "marks": 3}, {"criterion": "Eccentricity result", "marks": 3}],
            })

    sp_plan = SubPartPlan(
        label="b",
        marks=6,
        bloom="L3",
        co="CO3",
        topic="Orbital Maneuvers",
        evidence_texts=("Apogee and perigee distances determine orbital eccentricity.",),
        evidence_block_ids=(("tb_699",),),
    )
    client = _RetryToValidL3Client()
    agent = WritingAgent(api_client=client, max_attempts=3)
    sp, err_code, _ = agent._generate_subpart(sp_plan, subject="Satellite Communication")

    assert sp is not None and err_code is None
    assert sp.label == "b"
    assert sp.marks == 6
    assert sp.bloom == "L3"
    assert sp.co == "CO3"
    assert sp.topic == "Orbital Maneuvers"
    assert sum(m["marks"] for m in sp.marking_scheme) == 6
    assert len(client.prompts) == 2
    assert "Put an approved L3 action verb FIRST" in client.prompts[1]


# --- Phase 17K: Workstream B (Planning & Evidence Allocation) ---


def test_b1_fragmentary_topics_rejected_while_valid_headings_preserved():
    from backend.agents.planning_agent import is_valid_topic

    for bad in (
        "If the semi-major axis is 25 000 km, ra cannot be 8000 km. Therefore",
        "Therefore, from both the methods we obtain",
        "This gives two solutions for the orbital inclination",
        "Suppose the satellite is in a circular orbit",
    ):
        assert is_valid_topic(bad) is False

    for good in (
        "Keplerian Orbital Elements",
        "Apogee and Perigee Calculations",
        "Satellite Link Budget Analysis",
    ):
        assert is_valid_topic(good) is True


def test_b2_valid_heading_and_body_fallback_work_without_headings():
    from types import SimpleNamespace
    from backend.agents.planning_agent import _extract_module_topics_and_evidence_items

    blocks = [
        SimpleNamespace(id="b1", page=22, block_role="BODY", text="If the semi-major axis is 25 000 km, ra cannot be 8000 km. Therefore"),
        SimpleNamespace(id="b2", page=22, block_role="BODY", text="Elliptical Orbit Eccentricity and Apogee Distance. Apogee distance equals a(1+e) and perigee equals a(1-e)."),
        SimpleNamespace(id="b3", page=23, block_role="BODY", text="Orbital Period Determination. Kepler third law relates orbital period T to semi-major axis a."),
    ]
    artifact = SimpleNamespace(text_blocks=blocks)
    topics, ev_items = _extract_module_topics_and_evidence_items(artifact, p_start=22, p_end=23)
    assert all(not t.startswith("If the semi-major axis") for t in topics)
    assert any("Elliptical Orbit" in t or "Orbital Period" in t for t in topics)
    assert len(ev_items) == 3


def test_b3_legitimately_shared_evidence_remains_allowed():
    from backend.agents.planning_agent import _EvidenceItem, _select_evidence_items_for_topic

    # Sparse module with <= 3 items: shared evidence must remain allowed
    sparse = [
        _EvidenceItem("Apogee and perigee formulas: ra = a(1+e), rp = a(1-e).", ("tb_1",), (22,), heading="Orbital Parameters"),
        _EvidenceItem("Eccentricity e = (ra - rp) / (ra + rp).", ("tb_2",), (22,), heading="Orbital Parameters"),
    ]
    sel1 = _select_evidence_items_for_topic("Orbital Parameters", sparse, offset=0, discourage_block_ids=set())
    used = {it.block_ids for it in sel1}
    sel2 = _select_evidence_items_for_topic("Orbital Parameters", sparse, offset=1, discourage_block_ids=used)
    assert len(sel1) == 2 and len(sel2) == 2
    assert {it.block_ids for it in sel1} == {it.block_ids for it in sel2}


def test_b4_bec714a_see_module2_q4_pattern_diversifies_when_distinct_evidence_exists():
    from backend.agents.planning_agent import _EvidenceItem, _select_evidence_items_for_topic

    # Rich module (> 3 items): subparts should not blindly copy identical top-3 blocks
    rich = [
        _EvidenceItem("Apogee distance ra = a(1+e) and perigee distance rp = a(1-e) for elliptical orbits.", ("tb_320",), (22,), heading="Orbital Geometry"),
        _EvidenceItem("Eccentricity e = (ra - rp)/(ra + rp) with numerical example a = 25000 km.", ("tb_328",), (22,), heading="Orbital Geometry"),
        _EvidenceItem("Orbital velocity v = sqrt(mu*(2/r - 1/a)) at perigee and apogee.", ("tb_329",), (22,), heading="Orbital Velocity"),
        _EvidenceItem("Orbital period T = 2*pi*sqrt(a^3/mu) for Earth-centred satellites.", ("tb_335",), (24,), heading="Orbital Period"),
        _EvidenceItem("Inclination and ascending node define orbital plane orientation.", ("tb_340",), (25,), heading="Orbital Plane"),
    ]
    sel_a = _select_evidence_items_for_topic("Orbital Geometry", rich, offset=4, discourage_block_ids=set())
    used = {it.block_ids for it in sel_a}
    sel_b = _select_evidence_items_for_topic("Orbital Velocity", rich, offset=5, discourage_block_ids=used)
    assert [it.block_ids for it in sel_a] != [it.block_ids for it in sel_b]


# --- Phase 17L: Workstream A (Evidence-Aware EvaluationAgent) ---


def test_a1_bad601_q6_pattern_receives_isolated_subpart_evidence_and_passes():
    from backend.agents.contracts import AgentContext, GeneratedQuestion, QuestionPlan, SubPart
    from backend.agents.evaluation_agent import EvaluationAgent

    plan = QuestionPlan(
        slot_id="module_3_Q6",
        module_idx=3,
        module_id="module_3",
        global_q_idx=6,
        total_marks=10,
        partition=[6, 4],
        co="CO3",
        bloom="L4",
        topic="Shallow Learning",
        sub_part_plans=[
            SubPartPlan("a", 6, "L4", "CO3", "Shallow Learning", ("Shallow learning uses 1-2 hidden layers.",), (("tb_93",),), ((34,),)),
            SubPartPlan("b", 4, "L4", "CO3", "Deep Learning", ("Deep learning uses multiple hidden layers for hierarchical feature abstraction.",), (("tb_95",),), ((35,),)),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_3_Q6",
        module_idx=3,
        module_id="module_3",
        global_q_idx=6,
        marks=10,
        bloom="L4",
        co="CO3",
        topic="Shallow Learning",
        sub_questions=[
            SubPart("a", 6, "Analyse the relationship between one versus two hidden layers in a shallow neural network.", "Shallow Learning", "Sol a", [{"criterion": "c", "marks": 6}], "L4", "CO3"),
            SubPart("b", 4, "Analyse the relationship between successive hidden layers in a deep network and feature abstraction.", "Deep Learning", "Sol b", [{"criterion": "c", "marks": 4}], "L4", "CO3"),
        ],
    )
    ctx = AgentContext(request={"subject": "DL"}, blueprint=None, artifact=None, marks_split=[[6, 4]], plans=[plan], questions=[q])
    captured = {}

    class _EvidenceAwareMockClient:
        def call(self, prompt, **kwargs):
            captured["prompt"] = prompt
            marker = "Questions:\n"
            captured["items"] = json.loads(prompt.split(marker, 1)[1])
            return json.dumps({
                "verdicts": [{"slot_id": "module_3_Q6", "verdict": "pass", "grounding_status": "GROUNDED"}]
            })

    res = EvaluationAgent(api_client=_EvidenceAwareMockClient()).run(ctx)
    items = captured["items"]
    assert items[0]["parent_topic"] == "Shallow Learning"
    assert items[0]["sub_questions"][0]["evidence_texts"] == ["Shallow learning uses 1-2 hidden layers."]
    assert items[0]["sub_questions"][1]["subpart_topic"] == "Deep Learning"
    assert items[0]["sub_questions"][1]["evidence_texts"] == ["Deep learning uses multiple hidden layers for hierarchical feature abstraction."]
    assert items[0]["sub_questions"][0]["evidence_refs"] == [["tb_93"]]
    assert items[0]["sub_questions"][1]["evidence_refs"] == [["tb_95"]]
    assert res.payload.verdicts[0].verdict == "pass"
    prov = res.telemetry["evaluation_provenance"]
    assert prov["contract_version"] == "17I-v2-evidence-aware"
    assert prov["evidence_text_supplied"] is True
    assert prov["evaluated_slots"][0]["grounding_status"] == "GROUNDED"


def test_a2_genuine_off_topic_question_still_rejected():
    from backend.agents.contracts import AgentContext, GeneratedQuestion, QuestionPlan, SubPart
    from backend.agents.evaluation_agent import EvaluationAgent

    plan = QuestionPlan(
        slot_id="module_1_Q1", module_idx=1, module_id="module_1", global_q_idx=1, total_marks=10, partition=[6, 4],
        co="CO1", bloom="L2", topic="Kepler Laws",
        sub_part_plans=[
            SubPartPlan("a", 6, "L2", "CO1", "Kepler Laws", ("Kepler three laws describe planetary orbits.",), (("tb_10",),)),
            SubPartPlan("b", 4, "L2", "CO1", "Orbital Elements", ("Orbital elements include eccentricity and inclination.",), (("tb_11",),)),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_1_Q1", module_idx=1, module_id="module_1", global_q_idx=1, marks=10, bloom="L2", co="CO1", topic="Kepler Laws",
        sub_questions=[
            SubPart("a", 6, "Explain HTTP cookie session management in web browsers.", "Kepler Laws", "Sol", [{"criterion": "c", "marks": 6}], "L2", "CO1"),
            SubPart("b", 4, "Describe eccentricity and inclination of satellite orbits.", "Orbital Elements", "Sol", [{"criterion": "c", "marks": 4}], "L2", "CO1"),
        ],
    )
    ctx = AgentContext(request={"subject": "SatCom"}, blueprint=None, artifact=None, marks_split=[[6, 4]], plans=[plan], questions=[q])

    class _OffTopicClient:
        def call(self, prompt, **kwargs):
            return json.dumps({
                "verdicts": [{
                    "slot_id": "module_1_Q1",
                    "verdict": "fail",
                    "grounding_status": "UNSUPPORTED",
                    "reason_code": "OFF_TOPIC",
                    "detail": "Subpart (a) asks about HTTP cookies instead of Kepler Laws.",
                }]
            })

    res = EvaluationAgent(api_client=_OffTopicClient()).run(ctx)
    v = res.payload.verdicts[0]
    assert v.verdict == "fail" and v.reason_code == "OFF_TOPIC"
    assert res.telemetry["evaluation_provenance"]["evaluated_slots"][0]["grounding_status"] == "UNSUPPORTED"


def test_a3_unsupported_contradicted_insufficient_and_unverified_distinguishable():
    from backend.agents.contracts import AgentContext, GeneratedQuestion, QuestionPlan, SubPart
    from backend.agents.evaluation_agent import EvaluationAgent

    def _q(slot_id: str):
        return GeneratedQuestion(
            slot_id=slot_id, module_idx=1, module_id="module_1", global_q_idx=1, marks=10, bloom="L2", co="CO1", topic="Orbits",
            sub_questions=[SubPart("a", 10, "Explain geostationary satellite altitude and orbital period.", "Orbits", "Sol", [{"criterion": "c", "marks": 10}], "L2", "CO1")],
        )

    plan = QuestionPlan("Q1", 1, "m1", 1, 10, [10], "CO1", "L2", "Orbits", [SubPartPlan("a", 10, "L2", "CO1", "Orbits", ("GEO altitude is 35786 km.",), (("tb_1",),))])
    ctx = AgentContext(request={"subject": "SatCom"}, blueprint=None, artifact=None, marks_split=[[10]], plans=[plan, QuestionPlan("Q2", 1, "m1", 2, 10, [10], "CO1", "L2", "Orbits", [SubPartPlan("a", 10, "L2", "CO1", "Orbits", ("GEO altitude is 35786 km.",), (("tb_1",),))]), QuestionPlan("Q3", 1, "m1", 3, 10, [10], "CO1", "L2", "Orbits", [SubPartPlan("a", 10, "L2", "CO1", "Orbits", (), ())])], questions=[_q("Q1"), _q("Q2"), _q("Q3")])

    class _MultiStateClient:
        def call(self, prompt, **kwargs):
            return json.dumps({
                "verdicts": [
                    {"slot_id": "Q1", "verdict": "fail", "grounding_status": "UNSUPPORTED", "detail": "Not in evidence"},
                    {"slot_id": "Q2", "verdict": "fail", "grounding_status": "CONTRADICTED", "detail": "Contradicts 35786 km"},
                    {"slot_id": "Q3", "verdict": "unverified", "grounding_status": "INSUFFICIENT_EVIDENCE", "detail": "No evidence"},
                ]
            })

    res = EvaluationAgent(api_client=_MultiStateClient()).run(ctx)
    v_map = {v.slot_id: v for v in res.payload.verdicts}
    assert v_map["Q1"].verdict == "fail" and v_map["Q1"].reason_code == "UNSUPPORTED_CLAIM"
    assert v_map["Q2"].verdict == "fail" and v_map["Q2"].reason_code == "FACTUAL_ERROR"
    assert v_map["Q3"].verdict == "unverified" and v_map["Q3"].reason_code == "INSUFFICIENT_EVIDENCE"
    assert res.payload.degraded_mode is True


def test_a4_provider_failure_yields_unverified_and_preserves_provenance():
    from backend.agents.contracts import AgentContext, GeneratedQuestion, QuestionPlan, SubPart
    from backend.agents.evaluation_agent import EvaluationAgent

    plan = QuestionPlan("Q1", 1, "m1", 1, 10, [10], "CO1", "L2", "Orbits", [SubPartPlan("a", 10, "L2", "CO1", "Orbits", ("GEO altitude is 35786 km.",), (("tb_1",),))])
    q = GeneratedQuestion("Q1", 1, "m1", 1, 10, "L2", "CO1", "Orbits", [SubPart("a", 10, "Explain geostationary satellite altitude.", "Orbits", "Sol", [{"criterion": "c", "marks": 10}], "L2", "CO1")])
    ctx = AgentContext(request={"subject": "SatCom"}, blueprint=None, artifact=None, marks_split=[[10]], plans=[plan], questions=[q])

    class _FailClient:
        def call(self, **kwargs):
            raise RuntimeError("provider timeout")

    res = EvaluationAgent(api_client=_FailClient()).run(ctx)
    assert res.payload.degraded_mode is True
    assert res.payload.verdicts[0].verdict == "unverified"
    assert res.telemetry["evaluation_provenance"]["evaluated_slots"][0]["grounding_status"] == "UNVERIFIED"


# --- Phase 17M: Workstream D (Diagnostic Solution Integrity) ---


def test_d1_complete_persisted_solution_with_shortened_diagnostic_preview(tmp_path: Path):
    from types import SimpleNamespace
    from backend.agents.contracts import AgentContext, GeneratedQuestion, SubPart
    from backend.diagnostics.run_diagnostics import persist_run_diagnostics

    long_sol = "S" * 1600
    sp = SubPart("1a", 6, "Explain satellite link budget.", "Link Budget", long_sol, [{"criterion": "c", "marks": 6}], "L2", "CO1")
    q = GeneratedQuestion("Q1", 1, "M1", 1, 6, "L2", "CO1", "Link Budget", [sp])
    ctx = AgentContext(request={"subject": "SatCom"}, blueprint=None, artifact=None, marks_split=[[6]], questions=[q])

    target, err = persist_run_diagnostics("paper_d1", ctx, runs_dir=tmp_path)
    assert err is None and target is not None
    data = json.loads(target.read_text(encoding="utf-8"))
    sp_d = data["questions"][0]["sub_questions"][0]
    assert sp_d["original_solution_len"] == 1600
    assert sp_d["persisted_solution_len"] == 1600
    assert sp_d["persisted_solution_truncated"] is False
    assert sp_d["diagnostic_preview_truncated"] is True
    assert sp_d["diagnostic_preview_len"] == len(sp_d["solution"]) == 1214
    assert len(sp.solution) == 1600


def test_d2_genuinely_truncated_persisted_solution_and_missing_empty_cases(tmp_path: Path):
    from types import SimpleNamespace
    from backend.agents.contracts import AgentContext
    from backend.diagnostics.run_diagnostics import persist_run_diagnostics

    # 1. Genuinely truncated persisted solution (independently established via original_solution_len > len(solution))
    sp_trunc = SimpleNamespace(
        label="1a", marks=6, bloom="L2", co="CO1", topic="T", figure_id=None,
        text="Question text", solution="A" * 500, original_solution_len=1400, marking_scheme=[],
    )
    # 2. Missing solution (None) -> persisted_solution_truncated == "unknown"
    sp_missing = SimpleNamespace(
        label="1b", marks=4, bloom="L2", co="CO1", topic="T", figure_id=None,
        text="Question text 2", solution=None, marking_scheme=[],
    )
    # 3. Empty solution ("") -> 0 lengths, False truncation
    sp_empty = SimpleNamespace(
        label="1c", marks=4, bloom="L2", co="CO1", topic="T", figure_id=None,
        text="Question text 3", solution="", marking_scheme=[],
    )
    q = SimpleNamespace(slot_id="Q1", module_idx=1, marks=14, bloom="L2", co="CO1", topic="T", sub_questions=[sp_trunc, sp_missing, sp_empty])
    ctx = AgentContext(request={"subject": "SatCom"}, blueprint=None, artifact=None, marks_split=[], questions=[q])

    target, err = persist_run_diagnostics("paper_d2", ctx, runs_dir=tmp_path)
    assert err is None and target is not None
    data = json.loads(target.read_text(encoding="utf-8"))
    s0, s1, s2 = data["questions"][0]["sub_questions"]

    assert s0["original_solution_len"] == 1400
    assert s0["persisted_solution_len"] == 500
    assert s0["persisted_solution_truncated"] is True
    assert s0["diagnostic_preview_truncated"] is False
    assert s0["diagnostic_preview_len"] == 500

    assert s1["persisted_solution_len"] is None
    assert s1["persisted_solution_truncated"] == "unknown"
    assert s1["diagnostic_preview_truncated"] is False

    assert s2["original_solution_len"] == 0
    assert s2["persisted_solution_len"] == 0
    assert s2["persisted_solution_truncated"] is False
    assert s2["diagnostic_preview_truncated"] is False
