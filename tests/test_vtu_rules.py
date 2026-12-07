from __future__ import annotations

import json
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.agents.contracts import AgentContext, GeneratedQuestion, SubPart
from backend.agents.evaluation_agent import EvaluationAgent
from backend.agents.planning_agent import PlanningAgent, is_valid_topic
from backend.assessment.registry import resolve_blueprint
from backend.bloom.validator import check_vtu_question_hygiene, evaluate_cognitive_demand
from backend.extraction.artifact import DocumentArtifact, TextBlock


def test_vtu_hygiene_rejects_leaks_pronouns_multislot_and_trivia():
    assert check_vtu_question_hygiene("Define artificial intelligence and its core scope.", 4)[0] is True
    assert check_vtu_question_hygiene("Define entropy from the uploaded document.", 4)[1] == "META_LANGUAGE_LEAK"
    assert check_vtu_question_hygiene("Calculate velocity where the answer is 42 m/s.", 6)[1] == "ANSWER_LEAK"
    assert check_vtu_question_hygiene("Explain (a) orbits and (b) link budgets.", 6)[1] == "MULTI_SLOT_CONTAMINATION"
    assert check_vtu_question_hygiene("It explains how backpropagation updates weights.", 4)[1] == "SIBLING_INTERCONNECTED"
    assert check_vtu_question_hygiene("Explain this with reference to (a) above.", 4)[1] == "SIBLING_INTERCONNECTED"
    assert check_vtu_question_hygiene("Calculate the number of years between 1943 and 1956.", 6)[1] == "TRIVIAL_ARITHMETIC"


def test_l4_rejects_l5_evaluation_phrasing():
    outcome, _ = evaluate_cognitive_demand("Compare CNN and RNN and recommend which is better.", "L4")
    assert outcome == "FAIL"


def test_planning_agent_enforces_or_parity_and_topic_filters():
    assert is_valid_topic("T = 6.28 × (26 580 × 103)3/2") is False
    assert is_valid_topic("BAD402- Artificial Intelligence") is False
    assert is_valid_topic("What is AI ?") is False
    assert is_valid_topic("Note") is False
    assert is_valid_topic("Backpropagation Algorithm") is True

    cfg, _ = resolve_blueprint("IAT1", "VTU_2022_NEP")
    # Pass mismatched OR-pair splits; PlanningAgent must normalize OR pair parity
    mismatched_splits = [[6, 4], [5, 5]] * 5
    blocks = [TextBlock(id=f"tb_{i}", text=f"Topic Concept {i}", page=(i // 2) + 1, block_role="HEADING") for i in range(10)]
    artifact = DocumentArtifact("sha", "dummy.pdf", 5, blocks, [])
    ctx = AgentContext(request={"include_visuals": False}, blueprint=cfg, artifact=artifact, marks_split=mismatched_splits)
    res = PlanningAgent().run(ctx)
    plans = res.payload
    for pair in range(5):
        assert plans[pair * 2].partition == plans[pair * 2 + 1].partition


def test_evaluation_agent_catches_vtu_hygiene_and_sibling_dups_locally():
    class NeverCalledClient:
        def call(self, *a, **kw):
            return json.dumps({"verdicts": [{"slot_id": "module_1_Q1", "verdict": "pass"}]})

    sp_a = SubPart("a", 6, "Explain neural networks from the provided notes.", "NN", "Sol", [{"criterion": "C", "marks": 6}], "L2", "CO1")
    sp_b = SubPart("b", 4, "Describe activation functions in deep networks.", "Act", "Sol", [{"criterion": "C", "marks": 4}], "L2", "CO1")
    gq = GeneratedQuestion("module_1_Q1", 1, "module_1", 1, 10, "L2", "CO1", "NN", [sp_a, sp_b])
    ctx = AgentContext(request={}, blueprint=None, artifact=None, marks_split=[], questions=[gq])
    ev = EvaluationAgent(api_client=NeverCalledClient()).run(ctx)
    assert ev.payload.verdicts[0].verdict == "fail"
    assert ev.payload.verdicts[0].reason_code == "META_LANGUAGE_LEAK"
