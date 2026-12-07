"""Isolated unit & integration tests for VTU Question Normalizer (Phases 3-5)."""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List

import pytest

from backend.agents.contracts import (
    AgentContext,
    GeneratedQuestion,
    QuestionPlan,
    SubPart,
    SubPartPlan,
)
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.question_normalizer import (
    NOMINAL_MIN_PER_MARK,
    QuestionNormalizer,
    _estimate_subpart_deterministic,
    _verify_preservation,
)
from backend.assessment.registry import resolve_blueprint
from backend.export.export_gate import ExportGate
from backend.extraction.artifact import DocumentArtifact, TextBlock


class _MockLLMClient:
    """Deterministic mock API client returning queued JSON strings via `.call()`."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def call(
        self,
        prompt: str,
        schema: Any = None,
        image_path: Any = None,
        seed: Any = None,
        temperature: Any = None,
    ) -> str:
        self.calls += 1
        return self._responses.pop(0) if self._responses else "{}"


def _make_subpart(
    label: str = "a",
    marks: int = 6,
    text: str = "Explain the operation of a CDMA rake receiver with multipath fading mitigation.",
    topic: str = "CDMA Rake Receiver",
    bloom: str = "L2",
    co: str = "CO2",
    figure_id: str | None = None,
    image_path: str | None = None,
) -> SubPart:
    m1 = marks // 2
    m2 = marks - m1
    return SubPart(
        label=label,
        marks=marks,
        text=text,
        topic=topic,
        solution=f"Detailed solution covering {topic} with clear engineering steps.",
        marking_scheme=[
            {"step": "Key concept explanation", "marks": m1},
            {"step": "Supporting steps", "marks": m2},
        ],
        bloom=bloom,
        co=co,
        figure_id=figure_id,
        image_path=image_path,
    )


def _make_plan(
    slot_id: str = "Q1",
    module_idx: int = 1,
    bloom: str = "L2",
    co: str = "CO2",
    label: str = "a",
    marks: int = 6,
    topic: str = "CDMA Rake Receiver",
    evidence_texts: Tuple[str, ...] | List[str] | None = None,
    visual_required: bool = False,
) -> QuestionPlan:
    ev = tuple(evidence_texts) if evidence_texts is not None else (
        "CDMA rake receiver combines multipath signal components using correlator fingers to mitigate fading.",
    )
    return QuestionPlan(
        slot_id=slot_id,
        module_idx=module_idx,
        module_id=f"module_{module_idx}",
        global_q_idx=1,
        total_marks=marks,
        partition=[marks],
        co=co,
        bloom=bloom,
        topic=topic,
        sub_part_plans=[
            SubPartPlan(
                label=label,
                marks=marks,
                bloom=bloom,
                co=co,
                topic=topic,
                evidence_texts=ev,
                visual_required=visual_required,
            )
        ],
        visual_required=visual_required,
    )


def _make_question(
    slot_id: str = "Q1",
    module_idx: int = 1,
    bloom: str = "L2",
    co: str = "CO2",
    topic: str = "CDMA Rake Receiver",
    subparts: List[SubPart] | None = None,
) -> GeneratedQuestion:
    sps = subparts or [_make_subpart(bloom=bloom, co=co, topic=topic)]
    return GeneratedQuestion(
        slot_id=slot_id,
        module_idx=module_idx,
        module_id=f"module_{module_idx}",
        global_q_idx=1,
        marks=sum(sp.marks for sp in sps),
        bloom=bloom,
        co=co,
        topic=topic,
        sub_questions=sps,
    )


# 1. Appropriate VTU question (D2/D3) remains unchanged with 0 unnecessary LLM calls
def test_01_appropriate_vtu_question_unchanged() -> None:
    sp = _make_subpart(
        marks=6,
        text="Explain the architecture of MapReduce data flow in Hadoop for distributed batch processing.",
        topic="MapReduce Architecture",
        bloom="L2",
        co="CO1",
    )
    plan = _make_plan(
        bloom="L2",
        co="CO1",
        marks=6,
        topic="MapReduce Architecture",
        evidence_texts=("MapReduce processes distributed datasets through map, shuffle, sort, and reduce phases in Hadoop.",),
    )
    q = _make_question(bloom="L2", co="CO1", topic="MapReduce Architecture", subparts=[sp])
    client = _MockLLMClient([])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=True)
    upd, rec, calls = norm.assess_question(q, plan, subject="Big Data Analytics (BAD402)")

    assert rec.status == "ACCEPT_UNCHANGED"
    assert rec.normalization_required is False
    assert calls == 0
    assert client.calls == 0
    assert upd.sub_questions[0].text == sp.text


# 2. Excessive D5 question normalized when rewrite=True (BAD601 AI&ML example)
def test_02_excessive_d5_normalized_when_rewrite_enabled() -> None:
    sp = _make_subpart(
        marks=6,
        text="Analyze the convergence guarantees under non-convex stochastic objective functions for Q-learning updates.",
        topic="Q-Learning",
        bloom="L4",
        co="CO3",
    )
    plan = _make_plan(
        bloom="L4",
        co="CO3",
        marks=6,
        topic="Q-Learning",
        evidence_texts=("Q-learning updates action-value estimates using Bellman optimality backup and epsilon-greedy exploration.",),
    )
    q = _make_question(bloom="L4", co="CO3", topic="Q-Learning", subparts=[sp])

    sem_resp = json.dumps({
        "verified_bloom": "L4",
        "difficulty": "D5",
        "confidence": 0.92,
        "dimensions": {
            "bloom_alignment": "ALIGNED",
            "cognitive_complexity": "HIGH",
            "technical_depth": "GRADUATE_EXCESSIVE",
            "syllabus_relevance": "PARTIAL_EXTRAPOLATION",
            "expected_solving_time": "OVER_BUDGET",
            "question_clarity": "CLEAR",
            "marks_proportionality": "OVER_WEIGHTED",
        },
        "excessive_requirement": "Non-convex stochastic convergence guarantee proof",
        "excessive_reason": "Graduate-level stochastic approximation theory exceeds 6M undergraduate VTU Q-learning scope.",
        "normalization_required": True,
        "issues": ["EXCESSIVE_THEORY"],
    })
    rw_resp = json.dumps({
        "text": "Analyze the structural relationship between learning rate and discount factor in Q-learning value updates.",
        "solution": "Analyze the Q-learning update rule comparing learning rate alpha and discount factor gamma sensitivity.",
        "marking_scheme": [
            {"step": "Q-learning update equation", "marks": 2},
            {"step": "Sensitivity analysis of alpha and gamma", "marks": 4},
        ],
        "normalized_difficulty": "D3",
        "verified_bloom": "L4",
        "changes": ["Removed non-convex stochastic convergence proof; focused on Q-learning update parameters"],
    })
    client = _MockLLMClient([sem_resp, rw_resp])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=True)
    upd, rec, calls = norm.assess_question(q, plan, subject="Machine Learning (BAD601)")

    assert rec.status == "NORMALIZED"
    assert rec.original_difficulty == "D5"
    assert rec.normalized_difficulty == "D3"
    assert rec.verified_bloom == "L4"
    assert upd.sub_questions[0].bloom == "L4"
    assert "non-convex" not in upd.sub_questions[0].text.lower()
    assert rec.original_question is not None and rec.revised_question is not None
    assert calls == 2


# 3. D4 on L5/L6 or >=8M is NOT falsely flagged as defective
def test_03_d4_on_l5_not_falsely_flagged() -> None:
    sp = _make_subpart(
        marks=8,
        text="Evaluate the trade-offs between HDFS replication factor and NameNode memory overhead for large clusters.",
        topic="HDFS Architecture",
        bloom="L5",
        co="CO2",
    )
    plan = _make_plan(
        bloom="L5",
        co="CO2",
        marks=8,
        topic="HDFS Architecture",
        evidence_texts=("HDFS NameNode stores block metadata in memory; replication factor trades storage against fault tolerance.",),
    )
    q = _make_question(bloom="L5", co="CO2", topic="HDFS Architecture", subparts=[sp])
    sem_resp = json.dumps({
        "verified_bloom": "L5",
        "difficulty": "D4",
        "confidence": 0.9,
        "dimensions": {"bloom_alignment": "ALIGNED", "technical_depth": "UNDERGRAD_CORE"},
        "normalization_required": False,
        "issues": [],
    })
    client = _MockLLMClient([sem_resp])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=True, always_semantic_assess=True)
    upd, rec, _ = norm.assess_question(q, plan, subject="Big Data Analytics (BAD402)")

    assert rec.original_difficulty == "D4"
    assert rec.normalization_required is False
    assert rec.status == "ACCEPT_UNCHANGED"
    assert upd.sub_questions[0].text == sp.text


# 4. Bloom preservation across L2, L3, L4, L5, L6
@pytest.mark.parametrize(
    "bloom,text",
    [
        ("L2", "Explain how orthogonal spreading codes reduce multiple access interference in CDMA."),
        ("L3", "Compute the processing gain in dB for a CDMA system with chip rate 3.84 Mcps and bit rate 12.2 kbps."),
        ("L4", "Analyze the trade-offs between open-loop and closed-loop power control for mitigating the CDMA near-far problem."),
        ("L5", "Evaluate the spectral efficiency of OFDMA compared to SC-FDMA for LTE uplink transmission."),
        ("L6", "Design a two-stage MapReduce workflow under memory constraints to compute inverted word indices from web logs."),
    ],
)
def test_04_bloom_preservation_across_levels(bloom: str, text: str) -> None:
    sp = _make_subpart(marks=6, text=text, topic="Wireless & Distributed Systems", bloom=bloom, co="CO3")
    ok, _, reasons = _verify_preservation(sp, copy.deepcopy(sp), None)
    assert ok, f"Expected preservation pass for {bloom}, got {reasons}"


# 5. Forbidden Bloom downgrade (L4 -> L2) is rejected
def test_05_forbidden_bloom_downgrade_rejected() -> None:
    orig = _make_subpart(
        marks=6,
        text="Analyze the near-far problem in CDMA uplink power control.",
        topic="CDMA Power Control",
        bloom="L4",
        co="CO2",
    )
    downgraded = _make_subpart(
        marks=6,
        text="Explain the near-far problem in CDMA uplink power control.",
        topic="CDMA Power Control",
        bloom="L4",  # Even if metadata lies, lexical/cognitive check catches L2 verb "Explain"
        co="CO2",
    )
    ok, checks, reasons = _verify_preservation(orig, downgraded, None)
    assert ok is False
    assert checks["bloom"] is False
    assert any("BLOOM_NOT_PRESERVED" in r or "COGNITIVE_DEMAND_FAILED" in r for r in reasons)


# 6. Marks preservation verified
def test_06_marks_preservation_verified() -> None:
    orig = _make_subpart(marks=6, bloom="L2")
    bad = copy.deepcopy(orig)
    bad.marks = 4
    ok, checks, reasons = _verify_preservation(orig, bad, None)
    assert ok is False
    assert checks["marks"] is False
    assert "CONTRACT_MISMATCH:marks" in reasons


# 7. CO and Topic preservation verified
def test_07_co_and_topic_preservation_verified() -> None:
    orig = _make_subpart(marks=6, bloom="L2", co="CO2", topic="CDMA Rake Receiver")
    bad_co = copy.deepcopy(orig)
    bad_co.co = "CO4"
    ok1, ch1, _ = _verify_preservation(orig, bad_co, None)
    assert ok1 is False and ch1["co"] is False

    bad_topic = copy.deepcopy(orig)
    bad_topic.topic = "Unrelated Topic"
    ok2, ch2, _ = _verify_preservation(orig, bad_topic, None)
    assert ok2 is False and ch2["topic"] is False


# 8. Visual requirement preservation verified (figure_id / image_path must stay linked)
def test_08_visual_requirement_preservation_verified() -> None:
    orig = _make_subpart(
        marks=6,
        text="Explain the HDFS block replication pipeline shown in the given diagram.",
        topic="HDFS Replication",
        bloom="L2",
        figure_id="fig_hdfs_1",
        image_path="workspace/derived/bad402/fig_1.png",
    )
    cand_missing_ref = copy.deepcopy(orig)
    cand_missing_ref.text = "Explain the HDFS block replication pipeline in detail."
    ok, checks, reasons = _verify_preservation(orig, cand_missing_ref, None)
    assert ok is False
    assert checks["visual_requirement"] is False
    assert "CONTRACT_MISMATCH:visual_requirement" in reasons


# 9. Technically invalid normalization (multi-directive or hygiene failure) is rejected
def test_09_invalid_normalization_rejected() -> None:
    orig = _make_subpart(marks=6, text="Analyze the Bellman equation backup.", bloom="L4")
    bad = copy.deepcopy(orig)
    bad.text = "Define and explain and analyze and evaluate everything about Bellman equations?"
    ok, _, reasons = _verify_preservation(orig, bad, None)
    assert ok is False
    assert any("DIRECTIVE_VIOLATION" in r or "HYGIENE_FAILED" in r for r in reasons)


# 10. Bounded retry loop respects max_attempts
def test_10_bounded_retry_respects_max_attempts() -> None:
    sp = _make_subpart(
        marks=6,
        text="Analyze the convergence guarantees under non-convex stochastic objective functions for Q-learning.",
        topic="Q-Learning",
        bloom="L4",
    )
    plan = _make_plan(bloom="L4", marks=6, topic="Q-Learning")
    q = _make_question(bloom="L4", topic="Q-Learning", subparts=[sp])

    sem = json.dumps({"verified_bloom": "L4", "difficulty": "D5", "confidence": 0.9, "normalization_required": True})
    bad_rw = json.dumps({
        "normalized_text": "List the steps of Q-learning.",
        "normalized_solution": "List.",
        "marking_scheme": [{"step": "List", "marks": 6}],
        "normalized_difficulty": "D2",
    })
    client = _MockLLMClient([sem, bad_rw, bad_rw, bad_rw])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=True, max_attempts=2)
    upd, rec, calls = norm.assess_question(q, plan, subject="ML")

    assert calls == 3  # 1 semantic + 2 rewrite attempts max
    assert rec.status == "REJECTED"
    assert upd.is_unresolved is True
    assert upd.failure_code == "NORMALIZATION_REJECTED"


# 11. Failed normalization preserves original question text untouched
def test_11_failed_normalization_preserves_original_text() -> None:
    orig_text = "Analyze the convergence guarantees under non-convex stochastic objective functions for TD learning."
    sp = _make_subpart(marks=6, text=orig_text, topic="TD Learning", bloom="L4")
    plan = _make_plan(bloom="L4", marks=6, topic="TD Learning")
    q = _make_question(bloom="L4", topic="TD Learning", subparts=[sp])

    sem = json.dumps({"verified_bloom": "L4", "difficulty": "D5", "confidence": 0.9, "normalization_required": True})
    bad_rw = json.dumps({
        "normalized_text": "Define TD learning.",
        "normalized_solution": "Short.",
        "marking_scheme": [{"step": "Def", "marks": 6}],
    })
    client = _MockLLMClient([sem, bad_rw, bad_rw])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=True, max_attempts=2)
    upd, rec, _ = norm.assess_question(q, plan, subject="ML")

    assert rec.status == "REJECTED"
    assert upd.sub_questions[0].text == orig_text
    assert rec.original_question is not None


# 12. Shadow mode (enable_rewrite=False) never mutates questions even for D5
def test_12_shadow_mode_never_mutates_questions() -> None:
    orig_text = "Analyze the regret bound and convergence guarantees of multi-armed bandits."
    sp = _make_subpart(marks=6, text=orig_text, topic="Multi-Armed Bandits", bloom="L4")
    plan = _make_plan(bloom="L4", marks=6, topic="Multi-Armed Bandits")
    q = _make_question(bloom="L4", topic="Multi-Armed Bandits", subparts=[sp])

    norm = QuestionNormalizer(api_client=None, enable_rewrite=False)
    upd, rec, calls = norm.assess_question(q, plan, subject="ML")

    assert rec.original_difficulty == "D5"
    assert rec.normalization_required is True
    assert rec.status == "NORMALIZATION_REQUIRED"
    assert calls == 0
    assert upd.sub_questions[0].text == orig_text


# 13. D5 deterministic detection requires explicit supporting evidence fields
def test_13_d5_records_explicit_supporting_evidence() -> None:
    sp = _make_subpart(
        marks=4,
        text="Analyze the measure-theoretic convergence guarantees of policy gradient methods.",
        topic="Policy Gradient",
        bloom="L4",
    )
    sp_plan = SubPartPlan(
        label="a",
        marks=4,
        bloom="L4",
        co="CO4",
        topic="Policy Gradient",
        evidence_texts=("Policy gradient updates parameters using estimated expected return.",),
    )
    needs_llm, prelim = _estimate_subpart_deterministic(sp, sp_plan)
    assert needs_llm is True
    assert prelim.original_difficulty == "D5"
    assert prelim.excessive_requirement is not None
    assert prelim.excessive_reason is not None
    assert len(prelim.syllabus_evidence_examined) == 1


# 14. Over-packed multi-stage workload (4+ roman stages in 4M) flagged deterministically
def test_14_overpacked_roman_stages_flagged() -> None:
    sp = _make_subpart(
        marks=4,
        text="Apply BFS to (i) build adjacency list, (ii) trace queue, (iii) compute distances, and (iv) reconstruct path.",
        topic="BFS",
        bloom="L3",
    )
    sp_plan = SubPartPlan(
        label="a",
        marks=4,
        bloom="L3",
        co="CO1",
        topic="BFS",
        evidence_texts=("Breadth-first search traverses graph levels using a FIFO queue.",),
    )
    _, prelim = _estimate_subpart_deterministic(sp, sp_plan)
    assert prelim.normalization_required is True
    assert any("WORKLOAD_EXCESS" in i for i in prelim.issues)


# 15. Soft pacing signal uses 1.8 min/mark without hard-rejecting concise valid questions
def test_15_soft_pacing_signal_does_not_hard_reject() -> None:
    assert NOMINAL_MIN_PER_MARK == pytest.approx(1.8)
    sp = _make_subpart(
        marks=10,
        text="Design a distributed MapReduce pipeline for log aggregation with combiner optimization.",
        topic="MapReduce",
        bloom="L6",
    )
    sp_plan = SubPartPlan(
        label="a",
        marks=10,
        bloom="L6",
        co="CO3",
        topic="MapReduce",
        evidence_texts=("MapReduce combiners perform local map-side aggregation before shuffle.",),
    )
    _, prelim = _estimate_subpart_deterministic(sp, sp_plan)
    assert "18.0 min" in prelim.dimensions["expected_solving_time"]
    assert prelim.normalization_required is False


# 16. Unverified syllabus evidence marks UNVERIFIED without crashing
def test_16_missing_syllabus_evidence_handled_gracefully() -> None:
    sp = _make_subpart(marks=6, text="Explain OFDM cyclic prefix insertion in LTE.", topic="OFDM", bloom="L2")
    _, prelim = _estimate_subpart_deterministic(sp, None)
    assert prelim.dimensions["syllabus_relevance"] == "UNVERIFIED"
    assert prelim.syllabus_evidence_examined == []


# 17. AgentOrchestrator integrates QuestionNormalizer in shadow mode without altering ExportGate
def test_17_orchestrator_shadow_mode_integration() -> None:
    topics = [
        "Cellular Reuse", "Cellular Handoff", "Trunking Theory", "Co-channel Interference",
        "CDMA Spreading", "Power Control", "Rake Receiver", "Multipath Fading",
        "OFDM Cyclic Prefix", "MIMO Diversity", "Channel Estimation", "Channel Equalization",
        "LTE Frame", "SC-FDMA", "Resource Blocks", "Packet Scheduling",
        "5G NR", "Adaptive Beamforming", "Massive MIMO", "Network Slicing",
    ]
    blocks = [
        TextBlock(id=f"tb_{i}", text=topics[i], page=(i // 4) + 1, block_role="HEADING")
        for i in range(len(topics))
    ]
    artifact = DocumentArtifact(
        source_pdf_sha256="abc",
        source_pdf_path="dummy.pdf",
        page_count=5,
        text_blocks=blocks,
        figures=[],
    )
    bp, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    ctx = AgentContext(
        request={
            "subject": "Wireless Communications (BEC714A)",
            "assessment_type": "IAT1",
            "modules": [
                {"module_idx": 1, "module_id": "module_1", "title": "Cellular Concepts", "text": "Frequency reuse and handoff in cellular networks."},
                {"module_idx": 2, "module_id": "module_2", "title": "CDMA", "text": "CDMA spreading codes, power control, and rake receiver."},
            ],
        },
        blueprint=bp,
        artifact=artifact,
        marks_split=splits,
    )

    class _SeqMockClient:
        _domains = [
            "urban", "highway", "indoor", "maritime", "railway",
            "campus", "aerial", "suburban", "rural", "industrial",
            "satellite", "microcell", "picocell", "femtocell", "metro",
            "tunnel", "coastal", "desert", "alpine", "stadium",
        ]

        def __init__(self) -> None:
            self.calls = 0

        def call(self, prompt: str, schema: Any = None, image_path: Any = None, seed: Any = None, temperature: Any = None) -> str:
            self.calls += 1
            if "Audit these exam questions" in prompt:
                return json.dumps({
                    "verdicts": [{"slot_id": f"module_{(i // 2) + 1}_Q{i + 1}", "verdict": "pass"} for i in range(10)]
                })
            bloom = "L2"
            for lvl in ("L1", "L2", "L3", "L4", "L5", "L6"):
                if f"{lvl}-level" in prompt:
                    bloom = lvl
                    break
            topic_lines = [ln for ln in prompt.splitlines() if ln.startswith("Topic:")]
            topic = topic_lines[0].split(":", 1)[1].strip() if topic_lines else "Wireless Systems"
            dom = self._domains[self.calls % len(self._domains)]
            marks = 6 if "(a)" in prompt else 4
            if bloom == "L1":
                q_txt = f"Define {topic} in {dom} cellular deployment."
            elif bloom == "L2":
                q_txt = f"Explain {topic} behavior for {dom} propagation."
            elif bloom == "L3":
                q_txt = f"Calculate {topic} gain for {dom} 20 MHz band."
            elif bloom == "L4":
                q_txt = f"Analyze the relationship between {topic} and interference in {dom} links."
            elif bloom == "L5":
                q_txt = f"Evaluate {topic} SNR criteria and capacity trade-offs for {dom} users."
            else:
                if "(a)" in prompt:
                    q_txt = f"Design a {topic} scheduler under strict latency specifications for {dom} networks."
                else:
                    q_txt = f"Design a {topic} encoder meeting power budget requirements for {dom} terminals."
            return json.dumps({
                "text": q_txt,
                "solution": f"Step-by-step engineering answer for {topic} in {dom} scenario.",
                "marking_scheme": [
                    {"step": "Core principle", "marks": marks // 2},
                    {"step": "Application/derivation", "marks": marks - marks // 2},
                ],
            })

    orch = AgentOrchestrator(api_client=_SeqMockClient())
    assert orch.normalizer._enable_rewrite is False
    res = orch.run(ctx)

    assert res.success is True
    assert ctx.normalization_report is not None
    assert ctx.telemetry["normalization"]["mode"] == "shadow"
    assert ctx.telemetry["normalization"]["assessed"] == len(res.questions)
    paper_dict = {
        "status": res.paper_status,
        "modules": [{"questions": [q.to_dict() for q in res.questions]}],
    }
    assert ExportGate.evaluate_dict(paper_dict).passed is True


# 18. ECE (BEC714A) realistic D4 vs D5 distinction
def test_18_ece_bec714a_d4_vs_d5_distinction() -> None:
    d4_sp = _make_subpart(
        marks=6,
        text="Analyze the effect of Doppler spread on channel coherence time in mobile wireless propagation.",
        topic="Fading Channels",
        bloom="L4",
        co="CO2",
    )
    d4_plan = SubPartPlan(
        label="a",
        marks=6,
        bloom="L4",
        co="CO2",
        topic="Fading Channels",
        evidence_texts=("Doppler spread is inversely proportional to channel coherence time in mobile fading channels.",),
    )
    _, a4 = _estimate_subpart_deterministic(d4_sp, d4_plan)
    assert a4.normalization_required is False

    d5_sp = _make_subpart(
        marks=6,
        text="Analyze the asymptotic minimax outage capacity using measure-theoretic stochastic calculus.",
        topic="Fading Channels",
        bloom="L4",
        co="CO2",
    )
    _, a5 = _estimate_subpart_deterministic(d5_sp, d4_plan)
    assert a5.original_difficulty == "D5"
    assert a5.normalization_required is True


# 19. Truncated/incomplete solution must NOT trigger QUESTION_DEFECT / NORMALIZATION_REQUIRED
def test_19_truncated_solution_classified_as_solution_defect_not_question_normalization() -> None:
    sp = _make_subpart(
        marks=4,
        text="Illustrate the derivation of the orbital period expression for a satellite in an elliptical orbit.",
        topic="Kepler's Third Law",
        bloom="L2",
        co="CO1",
    )
    sp.solution = "Start with gravitational force..."  # Truncated solution
    plan = _make_plan(
        bloom="L2",
        co="CO1",
        marks=4,
        topic="Kepler's Third Law",
        evidence_texts=("The orbital period in an elliptical orbit is T = 2*pi*a^(3/2)/sqrt(mu).",),
    )
    q = _make_question(bloom="L2", co="CO1", topic="Kepler's Third Law", subparts=[sp])

    sem_resp = json.dumps({
        "verified_bloom": "L3",
        "difficulty": "D2",
        "confidence": 0.88,
        "syllabus_relevance": "GROUNDED",
        "normalization_required": True,
        "issues": ["Model solution appears truncated/incomplete"],
    })
    client = _MockLLMClient([sem_resp])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=False, always_semantic_assess=True)
    upd, rec, _ = norm.assess_question(q, plan, subject="Satellite Communication (BEC714A)")

    assert rec.normalization_required is False
    assert rec.defect_classification == "SOLUTION_DEFECT"
    assert rec.status == "SOLUTION_DEFECT"
    assert upd.sub_questions[0].text == sp.text


# 20. Missing syllabus evidence must produce INSUFFICIENT_EVIDENCE (not ACCEPT_UNCHANGED or NORMALIZATION_REQUIRED)
def test_20_missing_evidence_classified_as_insufficient_evidence() -> None:
    sp = _make_subpart(
        marks=6,
        text="Design a link-budget model for a geostationary satellite downlink.",
        topic="Link Budget",
        bloom="L6",
        co="CO5",
    )
    plan = _make_plan(
        bloom="L6",
        co="CO5",
        marks=6,
        topic="Link Budget",
        evidence_texts=(),
    )
    q = _make_question(bloom="L6", co="CO5", topic="Link Budget", subparts=[sp])

    sem_resp = json.dumps({
        "verified_bloom": "L5",
        "difficulty": "D4",
        "confidence": 0.85,
        "syllabus_relevance": "OUT_OF_SYLLABUS",
        "normalization_required": True,
        "issues": ["No prescribed syllabus evidence provided to verify topic coverage"],
    })
    client = _MockLLMClient([sem_resp])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=False, always_semantic_assess=True)
    _, rec, _ = norm.assess_question(q, plan, subject="Satellite Communication (BEC714A)")

    assert rec.normalization_required is False
    assert rec.assessment_completeness == "INSUFFICIENT_EVIDENCE"
    assert rec.defect_classification == "INSUFFICIENT_EVIDENCE"
    assert rec.status == "INSUFFICIENT_EVIDENCE"


# 21. LLM failure/parse error produces ASSESSMENT_FAILURE without triggering question normalization
def test_21_assessment_failure_does_not_trigger_question_normalization() -> None:
    sp = _make_subpart(marks=6, text="Explain OFDM cyclic prefix insertion in LTE.", topic="OFDM", bloom="L2")
    plan = _make_plan(bloom="L2", marks=6, topic="OFDM", evidence_texts=("OFDM uses cyclic prefix to mitigate ISI.",))
    q = _make_question(bloom="L2", topic="OFDM", subparts=[sp])

    client = _MockLLMClient(["not valid json"])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=False, always_semantic_assess=True)
    _, rec, _ = norm.assess_question(q, plan, subject="Wireless")

    assert rec.normalization_required is False
    assert rec.assessment_completeness == "ASSESSMENT_FAILURE"
    assert rec.defect_classification == "INSUFFICIENT_EVIDENCE"


# 22. Genuine Bloom mismatch with sufficient evidence & complete solution still triggers QUESTION_DEFECT
def test_22_genuine_bloom_mismatch_with_sufficient_evidence_triggers_question_defect() -> None:
    sp = _make_subpart(
        marks=4,
        text="Design a mini-batch SGD training procedure by listing batch size and epochs.",
        topic="Mini-batch SGD",
        bloom="L6",
        co="CO5",
    )
    plan = _make_plan(
        bloom="L6",
        co="CO5",
        marks=4,
        topic="Mini-batch SGD",
        evidence_texts=("Mini-batch SGD updates parameters using gradient averages over B samples.",),
    )
    q = _make_question(bloom="L6", co="CO5", topic="Mini-batch SGD", subparts=[sp])

    sem_resp = json.dumps({
        "verified_bloom": "L4",
        "difficulty": "D2",
        "confidence": 0.92,
        "syllabus_relevance": "GROUNDED",
        "normalization_required": True,
        "issues": ["Question asks only to list/analyze parameters without architectural synthesis"],
    })
    client = _MockLLMClient([sem_resp])
    norm = QuestionNormalizer(api_client=client, enable_rewrite=False, always_semantic_assess=True)
    _, rec, _ = norm.assess_question(q, plan, subject="Deep Learning (BAD601)")

    assert rec.normalization_required is True
    assert rec.defect_classification == "QUESTION_DEFECT"
    assert rec.assessment_completeness == "ASSESSMENT_COMPLETE"
    assert rec.status == "NORMALIZATION_REQUIRED"


# 23. Phase 10 calibration must exclude PENDING rows and report NEEDS_MORE_HUMAN_LABELS
def test_23_phase10_calibration_ignores_pending_rows() -> None:
    from scripts.adjudicate_normalizer import compute_calibration

    rows = [
        {
            "paper": "BAD601",
            "priority_tier": "P1_QUESTION_DEFECT",
            "predicted_bloom": "L4",
            "predicted_difficulty": "D2",
            "provider_model": "groq",
            "syllabus_evidence": "tb_184",
            "model_issues_and_reasoning": "decision=NORMALIZATION_REQUIRED",
            "HUMAN_BLOOM_LEVEL": "PENDING",
            "HUMAN_DIFFICULTY": "PENDING",
            "HUMAN_DECISION": "PENDING",
        }
    ]
    cal = compute_calibration(rows)
    assert cal["status"] == "NEEDS_MORE_HUMAN_LABELS"
    assert cal["human_reviewed_records"] == 0
    assert cal["pending_records"] == 1
    assert cal["bloom_level_agreement"] is None
    assert cal["difficulty_level_agreement"] is None


# 24. Phase 10 calibration computes separate Bloom and difficulty agreement & confusion matrices
def test_24_phase10_calibration_computes_bloom_and_difficulty_separately() -> None:
    from scripts.adjudicate_normalizer import compute_calibration

    rows = [
        {
            "paper": "BAD601",
            "priority_tier": "P1_QUESTION_DEFECT",
            "predicted_bloom": "L4",
            "predicted_difficulty": "D2",
            "provider_model": "groq",
            "syllabus_evidence": "tb_184",
            "model_issues_and_reasoning": "decision=NORMALIZATION_REQUIRED",
            "HUMAN_BLOOM_LEVEL": "L4",
            "HUMAN_DIFFICULTY": "D3",
            "HUMAN_DECISION": "QUESTION_DEFECT",
        },
        {
            "paper": "BEC714A",
            "priority_tier": "P5_ACCEPT_D3_D4_SAMPLE",
            "predicted_bloom": "L5",
            "predicted_difficulty": "D3",
            "provider_model": "nvidia_nim",
            "syllabus_evidence": "tb_10",
            "model_issues_and_reasoning": "decision=ACCEPT_UNCHANGED",
            "HUMAN_BLOOM_LEVEL": "L5",
            "HUMAN_DIFFICULTY": "D3",
            "HUMAN_DECISION": "ACCEPT",
        },
    ]
    cal = compute_calibration(rows)
    assert cal["human_reviewed_records"] == 2
    assert cal["bloom_level_agreement"] == 1.0
    assert cal["difficulty_level_agreement"] == 0.5
    assert cal["false_positive_normalization_rate"] == 0.0
    assert cal["false_negative_normalization_rate"] == 0.0
    assert cal["bloom_confusion_matrix"]["L4"]["L4"] == 1
    assert cal["difficulty_confusion_matrix"]["D3"]["D2"] == 1


# 25. Planning topic quality filters noisy slide fragments while preserving valid technical headings
def test_25_planning_topic_quality_filters_fragments_and_accepts_technical() -> None:
    from backend.agents.planning_agent import clean_topic, is_valid_topic

    # Observed Phase 11 defects must be rejected
    assert is_valid_topic(clean_topic("learning")) is False
    assert is_valid_topic(clean_topic("No need to think ahead!")) is False
    assert is_valid_topic(clean_topic("A task environment is stochastic if uncertainty about outcomes is quantified in")) is False

    # Valid technical headings must remain accepted
    assert is_valid_topic(clean_topic("Heuristic Search Algorithms")) is True
    assert is_valid_topic(clean_topic("CDMA Rake Receiver")) is True
    assert is_valid_topic(clean_topic("MapReduce Data Flow")) is True
    assert is_valid_topic(clean_topic("OFDM")) is True


# 26. PlanningAgent prefers substantive technical topics over historical timeline headings when >=4 exist
def test_26_planning_prefers_technical_over_historical_when_sufficient() -> None:
    from backend.agents.planning_agent import _extract_module_topics_and_evidence

    blocks = [
        TextBlock(id="tb1", text="AI adopts the scientific method (1987-present)", page=1, block_role="HEADING"),
        TextBlock(id="tb2", text="State Space Search Algorithms", page=1, block_role="HEADING"),
        TextBlock(id="tb3", text="Informed Heuristic Search", page=1, block_role="HEADING"),
        TextBlock(id="tb4", text="Adversarial Game Playing", page=1, block_role="HEADING"),
        TextBlock(id="tb5", text="Constraint Satisfaction Problems", page=1, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=1, text_blocks=blocks, figures=[])
    topics, _ = _extract_module_topics_and_evidence(art, 1, 1)
    assert "AI adopts the scientific method (1987-present)" not in topics
    assert len(topics) == 4


# 27. QuestionNormalizer.run accounts for every planned slot explicitly
def test_27_normalizer_per_slot_accounting_complete() -> None:
    from backend.agents.contracts import SlotFailure

    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=1, text_blocks=[], figures=[])
    plans = [
        _make_plan(slot_id="module_1_Q1", bloom="L2", marks=6, evidence_texts=("Valid evidence text here.",)),
        _make_plan(slot_id="module_1_Q2", bloom="L2", marks=6, evidence_texts=()),  # INSUFFICIENT_EVIDENCE
        _make_plan(slot_id="module_2_Q3", bloom="L2", marks=6, evidence_texts=("Valid evidence.",)),  # GENERATION_FAILED
        _make_plan(slot_id="module_2_Q4", bloom="L2", marks=6, evidence_texts=("Valid evidence.",)),  # NOT_GENERATED
    ]
    q1 = _make_question(slot_id="module_1_Q1", bloom="L2", subparts=[
        _make_subpart(marks=6, text="Explain BFS search using a FIFO queue.", topic="BFS", bloom="L2")
    ])
    q2 = _make_question(slot_id="module_1_Q2", bloom="L2", subparts=[
        _make_subpart(marks=6, text="Explain DFS search using a stack.", topic="DFS", bloom="L2")
    ])
    ctx = AgentContext(
        request={"subject": "AI"},
        blueprint=cfg,
        artifact=art,
        marks_split=splits,
        plans=plans,
        questions=[q1, q2],
        writing_failures=[SlotFailure("module_2_Q3", "COGNITIVE_DEMAND_MISMATCH", "Failed")],
    )
    norm = QuestionNormalizer(api_client=None, enable_rewrite=False)
    res = norm.run(ctx)
    acct = res.telemetry["slot_accounting"]
    assert res.telemetry["planned"] == 4
    assert acct["module_1_Q1"] == "ASSESSED"
    assert acct["module_1_Q2"] == "INSUFFICIENT_EVIDENCE"
    assert acct["module_2_Q3"] == "GENERATION_FAILED"
    assert acct["module_2_Q4"] == "NOT_GENERATED"


# 28. RefinementAgent passes SubPartPlan evidence_texts into repair prompt
def test_28_refinement_receives_evidence_texts() -> None:
    from backend.agents.contracts import AuditReport, SlotVerdict
    from backend.agents.refinement_agent import RefinementAgent

    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=1, text_blocks=[], figures=[])
    p = _make_plan(slot_id="module_4_Q7", bloom="L4", marks=6, evidence_texts=("Stochastic environments assign probabilities to transitions.",))
    q = _make_question(slot_id="module_4_Q7", bloom="L4", subparts=[
        _make_subpart(marks=6, text="Analyze stochastic environments.", topic="Task Environments", bloom="L4")
    ])
    ctx = AgentContext(
        request={"subject": "AI"},
        blueprint=cfg,
        artifact=art,
        marks_split=splits,
        plans=[p],
        questions=[q],
        audit_report=AuditReport(verdicts=[SlotVerdict("module_4_Q7", "fail", "local", "COGNITIVE_DEMAND_MISMATCH", "Needs comparison")]),
    )
    seen_prompts: List[str] = []

    class _SpyClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            seen_prompts.append(prompt)
            return json.dumps({
                "sub_parts": [{
                    "label": "a",
                    "text": "Compare deterministic and stochastic task environments in terms of state transition certainty.",
                    "solution": "Comparison of deterministic vs stochastic transitions.",
                    "marking_scheme": [{"criterion": "Comparison", "marks": 6}],
                }]
            })

    RefinementAgent(api_client=_SpyClient()).run(ctx)
    assert len(seen_prompts) == 1
    assert "Stochastic environments assign probabilities to transitions." in seen_prompts[0]


# 29-35: Phase 13 deterministic topic-quality & provenance tests
def test_29_leading_comma_fragment_rejected() -> None:
    from backend.agents.planning_agent import clean_topic, is_valid_topic

    assert is_valid_topic(clean_topic("256, with 16 sometimes being attempted for large models.")) is False
    assert is_valid_topic(", with 16 sometimes being attempted for large models") is False


def test_30_mid_sentence_because_fragment_rejected() -> None:
    from backend.agents.planning_agent import clean_topic, is_valid_topic

    assert is_valid_topic(clean_topic("learning rate and because it takes more steps to observe the entire training set.")) is False


def test_31_valid_lowercase_technical_topic_accepted() -> None:
    from backend.agents.planning_agent import clean_topic, is_valid_topic

    assert is_valid_topic(clean_topic("k-means clustering algorithm")) is True
    assert is_valid_topic(clean_topic("t-SNE dimensionality reduction")) is True


def test_32_valid_topic_with_parentheses_and_numeric_ranges_accepted() -> None:
    from backend.agents.planning_agent import clean_topic, is_valid_topic

    assert is_valid_topic(clean_topic("L2 regularization (weight decay)")) is True
    assert is_valid_topic(clean_topic("VGG-16 convolutional architecture (2014)")) is True


def test_33_relevant_historical_topic_preserved_when_technical_sparse() -> None:
    from backend.agents.planning_agent import _extract_module_topics_and_evidence

    blocks = [
        TextBlock(id="tb1", text="Artificial Intelligence History (1956-1969)", page=1, block_role="HEADING"),
        TextBlock(id="tb2", text="Dartmouth Workshop Foundations", page=1, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=1, text_blocks=blocks, figures=[])
    topics, _ = _extract_module_topics_and_evidence(art, 1, 1)
    assert "Artificial Intelligence History (1956-1969)" in topics


def test_34_no_valid_candidate_falls_back_cleanly_preserving_evidence() -> None:
    from backend.agents.planning_agent import _extract_module_topics_and_evidence

    blocks = [
        TextBlock(
            id="tb_bad",
            text="learning rate and because it takes more steps to observe the entire training set.",
            page=75,
            block_role="BODY",
        )
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=75, text_blocks=blocks, figures=[])
    topics, ev_texts = _extract_module_topics_and_evidence(art, 75, 75)
    assert topics == ["Core concepts (pages 75-75)"]
    assert len(ev_texts) == 1 and "entire training set" in ev_texts[0]


def test_35_source_textblock_provenance_preserved() -> None:
    from backend.agents.planning_agent import PlanningAgent

    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb_good", text="Minibatch Stochastic Gradient Descent", page=1, block_role="HEADING"),
        TextBlock(id="tb_ev", text="Minibatch stochastic gradient descent computes parameter updates over B training examples.", page=1, block_role="BODY"),
        TextBlock(id="tb_bad", text="256, with 16 sometimes being attempted for large models.", page=1, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "Deep Learning"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    assert res.success is True
    all_topics = [sp.topic for p in res.payload for sp in p.sub_part_plans]
    assert ", with 16 sometimes being attempted for large models" not in all_topics
    assert any("Minibatch stochastic gradient descent" in ev for p in res.payload for sp in p.sub_part_plans for ev in sp.evidence_texts)
