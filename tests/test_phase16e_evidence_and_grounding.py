"""Phase 16E Regression Tests: Evidence Selection, Continuation Deduplication & Grounding."""

from __future__ import annotations

from pathlib import Path

from backend.agents.contracts import AgentContext, SubPartPlan
from backend.agents.dedup import is_semantic_duplicate
from backend.agents.planning_agent import PlanningAgent, clean_topic
from backend.agents.writing_agent import _build_subpart_prompt
from backend.assessment.registry import resolve_blueprint
from backend.extraction.extractor import extract_document

CACHE_ROOT = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\cache")
BAD601_PDF = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\uploads\f1593134-455\original.pdf")
BEC714A_PDF = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\uploads\fdae9891-214\original.pdf")


def _run_planning(pdf_path: Path, course_code: str):
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    art = extract_document(pdf_path, cache_root=CACHE_ROOT)
    ctx = AgentContext(
        request={"course_code": course_code, "include_visuals": True},
        artifact=art,
        blueprint=cfg,
        marks_split=splits,
    )
    return art, PlanningAgent().run(ctx)


def test_01_bad601_m4_q7_selects_distinct_topics_and_m4_evidence() -> None:
    _, res = _run_planning(BAD601_PDF, "BAD601")
    q7 = [p for p in res.payload if p.slot_id == "module_4_Q7"][0]
    sp_a, sp_b = q7.sub_part_plans[0], q7.sub_part_plans[1]
    assert sp_a.topic == "Deep Learning Challenges"
    assert sp_b.topic == "Optimization for training deep models"
    assert sp_a.topic != sp_b.topic
    # Neither subpart should fall back to Why to Use Deep Learning (tb_127, tb_129, tb_132)
    a_ids = {bid for group in sp_a.evidence_block_ids for bid in group}
    b_ids = {bid for group in sp_b.evidence_block_ids for bid in group}
    assert not ({"tb_127", "tb_129", "tb_132"} & a_ids)
    assert not ({"tb_127", "tb_129", "tb_132"} & b_ids)
    assert "tb_142" in a_ids
    assert "tb_152" in b_ids


def test_02_continuation_headings_deduplicated_in_clean_topic() -> None:
    assert clean_topic("Deep Learning Challenges contd…") == "Deep Learning Challenges"
    assert clean_topic("Deep Learning contd..") == "Deep Learning"
    assert clean_topic("Optimization (continued)") == "Optimization"


def test_03_source_block_ids_and_pages_preserved_for_m4() -> None:
    _, res = _run_planning(BAD601_PDF, "BAD601")
    q7 = [p for p in res.payload if p.slot_id == "module_4_Q7"][0]
    for sp in q7.sub_part_plans:
        assert len(sp.evidence_block_ids) == len(sp.evidence_texts)
        assert len(sp.evidence_pages) == len(sp.evidence_texts)
        for pages in sp.evidence_pages:
            assert all(50 <= pg <= 66 for pg in pages)


def test_04_no_cross_module_evidence_leakage_in_bad601() -> None:
    art, res = _run_planning(BAD601_PDF, "BAD601")
    segs = {s.module_id: (s.page_start, s.page_end) for s in art.module_segments}
    for p in res.payload:
        ps, pe = segs[p.module_idx]
        for sp in p.sub_part_plans:
            for pages in sp.evidence_pages:
                assert all(ps <= pg <= pe for pg in pages)


def test_05_genuine_duplicate_questions_still_rejected() -> None:
    q1 = "Analyse the effect of increasing network depth on feature abstraction in deep learning architectures by comparing shallow networks with deep networks."
    q2 = "Analyse the effect of increasing network depth on feature abstraction in deep learning architectures comparing shallow vs deep networks."
    is_dup, matched = is_semantic_duplicate(q2, [q1], threshold=0.73)
    assert is_dup is True
    assert matched == q1


def test_06_l3_prompt_requires_hypothetical_framing_for_synthetic_inputs() -> None:
    sp = SubPartPlan(
        label="a",
        marks=6,
        bloom="L3",
        co="CO2",
        topic="K folds cross-validation",
        evidence_texts=("1. Slice data into k folds. 2. Average scores.",),
    )
    prompt = _build_subpart_prompt(sp, subject="Deep Learning")
    assert "hypothetical" in prompt.lower()
    assert "never present invented values as source-derived facts" in prompt.lower()


def test_07_source_derived_numerical_values_retain_provenance() -> None:
    _, res = _run_planning(BEC714A_PDF, "BEC714A")
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.planning_insufficient is False
    sp_a = q4.sub_part_plans[0]
    assert len(sp_a.evidence_block_ids) > 0
    assert all(len(ids) > 0 for ids in sp_a.evidence_block_ids)
