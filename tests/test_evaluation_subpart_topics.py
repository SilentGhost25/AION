"""Phase 14 Focused Regression Tests for EvaluationAgent Subpart-Level Topic Alignment."""

from __future__ import annotations

import json
from typing import Any, List

from backend.agents.contracts import (
    AgentContext,
    GeneratedQuestion,
    QuestionPlan,
    SubPart,
    SubPartPlan,
)
from backend.agents.evaluation_agent import EvaluationAgent
from backend.assessment.registry import resolve_blueprint
from backend.extraction.artifact import DocumentArtifact


def _build_ctx(plan: QuestionPlan, question: GeneratedQuestion) -> AgentContext:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=1, text_blocks=[], figures=[])
    return AgentContext(
        request={"subject": "Deep Learning and Reinforcement Learning"},
        blueprint=cfg,
        artifact=art,
        marks_split=splits,
        plans=[plan],
        questions=[question],
    )


def _sp(label: str, marks: int, text: str, topic: str, bloom: str = "L1", co: str = "CO1") -> SubPart:
    return SubPart(
        label=label,
        marks=marks,
        text=text,
        topic=topic,
        solution="Detailed answer.",
        marking_scheme=[{"criterion": "Core", "marks": marks}],
        bloom=bloom,
        co=co,
    )


def _extract_items_from_prompt(prompt: str) -> List[dict]:
    marker = "Questions:\n"
    idx = prompt.index(marker)
    return json.loads(prompt[idx + len(marker):])


# 1. Parent is Supervised Learning; subpart (b) is Unsupervised Learning -> evaluated against Unsupervised Learning, not falsely flagged
def test_01_subpart_differs_from_parent_topic_not_falsely_flagged() -> None:
    plan = QuestionPlan(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        total_marks=10,
        partition=[6, 4],
        co="CO1",
        bloom="L1",
        topic="Supervised Learning",
        sub_part_plans=[
            SubPartPlan("a", 6, "L1", "CO1", "Supervised Learning", ("Supervised learning uses labeled tuples.",)),
            SubPartPlan("b", 4, "L1", "CO1", "Unsupervised Learning", ("Unsupervised learning discovers clusters without target labels.",)),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        marks=10,
        bloom="L1",
        co="CO1",
        topic="Supervised Learning",
        sub_questions=[
            _sp("a", 6, "Define supervised learning with labeled input-output pairs.", "Supervised Learning"),
            _sp("b", 4, "List the key goals of clustering and density estimation in unsupervised learning.", "Unsupervised Learning"),
        ],
    )

    class _TopicAwareClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            items = _extract_items_from_prompt(prompt)
            assert "parent_topic" in items[0]
            assert items[0]["parent_topic"] == "Supervised Learning"
            assert items[0]["sub_questions"][1]["topic"] == "Unsupervised Learning"
            assert "evaluate EACH subpart against its own sub_questions[i].topic" in prompt
            return json.dumps({"verdicts": [{"slot_id": "module_1_Q1", "verdict": "pass"}]})

    res = EvaluationAgent(api_client=_TopicAwareClient()).run(_build_ctx(plan, q))
    assert res.payload.verdicts[0].verdict == "pass"


# 2. Subpart genuinely unrelated to its own subpart topic -> OFF_TOPIC still detected
def test_02_genuinely_off_topic_subpart_detected() -> None:
    plan = QuestionPlan(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        total_marks=10,
        partition=[6, 4],
        co="CO1",
        bloom="L1",
        topic="Supervised Learning",
        sub_part_plans=[
            SubPartPlan("a", 6, "L1", "CO1", "Supervised Learning", ()),
            SubPartPlan("b", 4, "L1", "CO1", "Unsupervised Learning", ()),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        marks=10,
        bloom="L1",
        co="CO1",
        topic="Supervised Learning",
        sub_questions=[
            _sp("a", 6, "Define supervised learning.", "Supervised Learning"),
            _sp("b", 4, "List the stages of TCP three-way handshake.", "Unsupervised Learning"),
        ],
    )

    class _OffTopicClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            items = _extract_items_from_prompt(prompt)
            sp_b = items[0]["sub_questions"][1]
            if "tcp" in sp_b["text"].lower() and "unsupervised" in sp_b["topic"].lower():
                return json.dumps({
                    "verdicts": [{
                        "slot_id": "module_1_Q1",
                        "verdict": "fail",
                        "reason_code": "OFF_TOPIC",
                        "detail": "Subpart (b) asks about TCP instead of Unsupervised Learning.",
                    }]
                })
            return json.dumps({"verdicts": [{"slot_id": "module_1_Q1", "verdict": "pass"}]})

    res = EvaluationAgent(api_client=_OffTopicClient()).run(_build_ctx(plan, q))
    assert res.payload.verdicts[0].failed is True
    assert res.payload.verdicts[0].reason_code == "OFF_TOPIC"


# 3. Two subparts have different topics -> each evaluated against its own plan
def test_03_two_subparts_evaluated_against_respective_plans() -> None:
    plan = QuestionPlan(
        slot_id="module_3_Q5",
        module_idx=3,
        module_id="module_3",
        global_q_idx=5,
        total_marks=10,
        partition=[6, 4],
        co="CO3",
        bloom="L3",
        topic="Shallow Learning",
        sub_part_plans=[
            SubPartPlan("a", 6, "L3", "CO3", "Shallow Learning", ()),
            SubPartPlan("b", 4, "L3", "CO3", "Deep Learning", ()),
        ],
    )
    # Deliberately put stale parent topic on sp(b).topic to verify SubPartPlan.topic takes precedence!
    q = GeneratedQuestion(
        slot_id="module_3_Q5",
        module_idx=3,
        module_id="module_3",
        global_q_idx=5,
        marks=10,
        bloom="L3",
        co="CO3",
        topic="Shallow Learning",
        sub_questions=[
            _sp("a", 6, "Compute logistic regression output for weights [1, 2] and input [0.5, 1.0].", "Shallow Learning", bloom="L3"),
            _sp("b", 4, "Calculate output shape of a 3x3 convolution over a 32x32x3 tensor in deep learning.", "Shallow Learning", bloom="L3"),
        ],
    )

    seen_items: List[dict] = []

    class _CaptureClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            seen_items.extend(_extract_items_from_prompt(prompt))
            return json.dumps({"verdicts": [{"slot_id": "module_3_Q5", "verdict": "pass"}]})

    EvaluationAgent(api_client=_CaptureClient()).run(_build_ctx(plan, q))
    assert seen_items[0]["sub_questions"][0]["topic"] == "Shallow Learning"
    assert seen_items[0]["sub_questions"][1]["topic"] == "Deep Learning"


# 4. Missing subpart topic -> falls back to parent QuestionPlan.topic
def test_04_missing_subpart_topic_falls_back_to_parent() -> None:
    plan = QuestionPlan(
        slot_id="module_2_Q3",
        module_idx=2,
        module_id="module_2",
        global_q_idx=3,
        total_marks=10,
        partition=[6, 4],
        co="CO2",
        bloom="L2",
        topic="Gradient Descent",
        sub_part_plans=[
            SubPartPlan("a", 6, "L2", "CO2", "", ()),
            SubPartPlan("b", 4, "L2", "CO2", "", ()),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_2_Q3",
        module_idx=2,
        module_id="module_2",
        global_q_idx=3,
        marks=10,
        bloom="L2",
        co="CO2",
        topic="Gradient Descent",
        sub_questions=[
            _sp("a", 6, "Explain batch gradient descent convergence.", "", bloom="L2"),
            _sp("b", 4, "Describe learning rate scheduling in gradient descent.", "", bloom="L2"),
        ],
    )

    seen_items: List[dict] = []

    class _CaptureClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            seen_items.extend(_extract_items_from_prompt(prompt))
            return json.dumps({"verdicts": [{"slot_id": "module_2_Q3", "verdict": "pass"}]})

    EvaluationAgent(api_client=_CaptureClient()).run(_build_ctx(plan, q))
    assert seen_items[0]["sub_questions"][0]["topic"] == "Gradient Descent"
    assert seen_items[0]["sub_questions"][1]["topic"] == "Gradient Descent"


# 5. Reordered generated subparts [(b), (a)] match SubPartPlan by label, not list position
def test_05_reordered_subparts_match_by_label() -> None:
    plan = QuestionPlan(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        total_marks=10,
        partition=[6, 4],
        co="CO1",
        bloom="L1",
        topic="Supervised Learning",
        sub_part_plans=[
            SubPartPlan("a", 6, "L1", "CO1", "Supervised Learning", ()),
            SubPartPlan("b", 4, "L1", "CO1", "Unsupervised Learning", ()),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        marks=10,
        bloom="L1",
        co="CO1",
        topic="Supervised Learning",
        sub_questions=[
            _sp("b", 4, "List clustering objectives in unsupervised learning.", "wrong"),
            _sp("a", 6, "Define supervised learning with labeled tuples.", "wrong"),
        ],
    )

    seen_items: List[dict] = []

    class _CaptureClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            seen_items.extend(_extract_items_from_prompt(prompt))
            return json.dumps({"verdicts": [{"slot_id": "module_1_Q1", "verdict": "pass"}]})

    EvaluationAgent(api_client=_CaptureClient()).run(_build_ctx(plan, q))
    assert seen_items[0]["sub_questions"][0]["label"] == "b"
    assert seen_items[0]["sub_questions"][0]["topic"] == "Unsupervised Learning"
    assert seen_items[0]["sub_questions"][1]["label"] == "a"
    assert seen_items[0]["sub_questions"][1]["topic"] == "Supervised Learning"


# 6. Existing sibling-dependence & local duplicate checks remain intact
def test_06_sibling_duplicate_still_caught_locally() -> None:
    plan = QuestionPlan(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        total_marks=10,
        partition=[6, 4],
        co="CO1",
        bloom="L1",
        topic="Supervised Learning",
        sub_part_plans=[
            SubPartPlan("a", 6, "L1", "CO1", "Supervised Learning", ()),
            SubPartPlan("b", 4, "L1", "CO1", "Unsupervised Learning", ()),
        ],
    )
    q = GeneratedQuestion(
        slot_id="module_1_Q1",
        module_idx=1,
        module_id="module_1",
        global_q_idx=1,
        marks=10,
        bloom="L1",
        co="CO1",
        topic="Supervised Learning",
        sub_questions=[
            _sp("a", 6, "Define supervised learning with labeled examples.", "Supervised Learning"),
            _sp("b", 4, "Define supervised learning with labeled examples.", "Unsupervised Learning"),
        ],
    )

    class _NeverCalledClient:
        def call(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("Should fail locally before batch API call")

    res = EvaluationAgent(api_client=_NeverCalledClient()).run(_build_ctx(plan, q))
    assert res.payload.verdicts[0].failed is True
    assert res.payload.verdicts[0].reason_code == "SIBLING_SIMILARITY"
