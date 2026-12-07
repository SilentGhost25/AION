"""Phase 16B Regression Tests: Evidence Reconstruction, Unicode Math Matching, and L3 Recognition."""

from __future__ import annotations

from pathlib import Path

from backend.agents.contracts import AgentContext
from backend.agents.planning_agent import (
    PlanningAgent,
    _extract_module_topics_and_evidence_items,
    _select_evidence_for_topic,
    _supports_l3_application,
)
from backend.assessment.registry import resolve_blueprint
from backend.diagnostics.run_diagnostics import _map_evidence_refs
from backend.extraction.artifact import DocumentArtifact, TextBlock
from backend.extraction.extractor import extract_document

CACHE_ROOT = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\cache")
BAD601_PDF = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\uploads\f1593134-455\original.pdf")
BAD402_PDF = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION_API_SIDE_APP\workspace\uploads\f7b048af-851\original.pdf")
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


# 1. BAD601 Module 2 K-fold procedure split across TextBlocks is reconstructed and accepted by PlanningAgent
def test_01_bad601_module2_kfold_procedure_reconstructed_and_accepted() -> None:
    art, res = _run_planning(BAD601_PDF, "BAD601")
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.planning_insufficient is False
    assert "module_2_Q4(a)" not in res.telemetry["insufficient_l3_evidence_slots"]
    assert "module_2_Q4(b)" not in res.telemetry["insufficient_l3_evidence_slots"]
    # Verify constituent blocks tb_82..tb_85 survived reconstruction in SubPartPlan
    sp_a = q4.sub_part_plans[0]
    assert any(set(["tb_82", "tb_83", "tb_84", "tb_85"]).issubset(set(bids)) for bids in sp_a.evidence_block_ids)
    # Original artifact TextBlocks remain unmutated
    tb_82 = [b for b in art.text_blocks if b.id == "tb_82"][0]
    assert "1. We will take" in tb_82.text and "5. We average" not in tb_82.text


# 2. Unicode bold Total Error equation recognition (NFKC matching without mutating source text)
def test_02_unicode_bold_total_error_equation_recognized() -> None:
    unicode_eq = "𝐓𝐨𝐭𝐚𝐥𝐄𝐫𝐫𝐨𝐫= 𝐁𝐢𝐚𝐬𝟐+ 𝐕𝐚𝐫𝐢𝐚𝐧𝐜𝐞+ 𝐈𝐫𝐫𝐞𝐝𝐮𝐜𝐢𝐛𝐥𝐞𝐄𝐫𝐫𝐨𝐫"
    ev_texts = [
        "Some unrelated introductory text about datasets and features.",
        unicode_eq,
    ]
    selected = _select_evidence_for_topic("Total Error Bias Variance", ev_texts, 0)
    assert selected[0] == unicode_eq  # Original Unicode notation preserved
    assert _supports_l3_application("Bias Variance Tradeoff", (unicode_eq,)) is True


# 3. KNN K=3 example recognition
def test_03_knn_k3_example_recognized() -> None:
    knn_ev = (
        "We will be using the K-Nearest Neighbors (KNN) algorithm. KNN has a complexity input, K. "
        "If K = 3, then, for a given input, we look to the nearest three data points and use them for our prediction.",
    )
    assert _supports_l3_application("KNN Complexity", knn_ev) is True


# 4. Numbered technical procedure qualifies when substantively grounded
def test_04_numbered_technical_procedure_qualifies() -> None:
    proc = (
        "Here's how it works: 1. Partition the dataset into k equal slices. "
        "2. Train the model on k-1 folds and test on the remaining fold. "
        "3. Compute the validation error metric for each fold and average the scores."
    )
    assert _supports_l3_application("Cross-Validation", (proc,)) is True


# 5. Numbered historical narrative does NOT qualify
def test_05_numbered_historical_narrative_rejected() -> None:
    hist = (
        "1. In 1943 McCulloch and Pitts proposed an artificial neuron model. "
        "2. In 1956 the Dartmouth workshop coined the term artificial intelligence. "
        "3. In 1969 Minsky and Papert published Perceptrons."
    )
    assert _supports_l3_application("History of AI (1943–1969)", (hist,)) is False
    assert _supports_l3_application("Early AI Milestones", (hist,)) is False


# 6. Generic numbered list does NOT qualify
def test_06_generic_numbered_list_rejected() -> None:
    generic = (
        "1. Deep learning is popular in modern industry. "
        "2. Many companies use neural networks for products. "
        "3. Hardware availability has improved over recent years."
    )
    assert _supports_l3_application("Deep Learning Overview", (generic,)) is False


# 7. Unrelated adjacent TextBlocks are NOT merged
def test_07_unrelated_adjacent_blocks_not_merged() -> None:
    art = DocumentArtifact(
        source_pdf_path="synthetic.pdf",
        source_pdf_sha256="deadbeef",
        page_count=2,
        text_blocks=[
            TextBlock(id="tb_1", page=1, block_role="BODY", text="1. First item in a descriptive list of advantages for neural networks."),
            TextBlock(id="tb_2", page=1, block_role="HEADING", text="Unrelated Section Heading"),
            TextBlock(id="tb_3", page=1, block_role="BODY", text="This paragraph discusses a completely separate topic with enough length."),
        ],
    )
    _, items = _extract_module_topics_and_evidence_items(art, 1, 2)
    assert all(not it.is_reconstructed for it in items)
    assert len(items) == 2


# 8. Cross-module evidence is NEVER merged
def test_08_cross_module_evidence_never_merged() -> None:
    art = DocumentArtifact(
        source_pdf_path="synthetic.pdf",
        source_pdf_sha256="deadbeef",
        page_count=4,
        text_blocks=[
            TextBlock(id="tb_m1", page=2, block_role="BODY", text="Here's how it works: 1. Split the data into k equal folds for training"),
            TextBlock(id="tb_m2", page=3, block_role="BODY", text="2. Compute the validation score on the held-out fold and average results."),
        ],
    )
    _, items_m1 = _extract_module_topics_and_evidence_items(art, 1, 2)
    _, items_m2 = _extract_module_topics_and_evidence_items(art, 3, 4)
    assert all(it.block_ids == ("tb_m1",) and it.pages == (2,) for it in items_m1)
    assert all(it.block_ids == ("tb_m2",) and it.pages == (3,) for it in items_m2)


# 9. Original TextBlock IDs and page provenance are preserved in diagnostics
def test_09_original_block_ids_and_page_provenance_preserved() -> None:
    art, res = _run_planning(BAD601_PDF, "BAD601")
    mapped = _map_evidence_refs(res.payload, art)
    q4_map = [m for m in mapped if m["slot_id"] == "module_2_Q4"][0]
    ev_refs = q4_map["sub_parts"][0]["evidence_refs"]
    assert ev_refs[0]["block_id"] == "tb_82"
    assert ev_refs[0]["constituent_block_ids"] == ["tb_82", "tb_83", "tb_84", "tb_85"]
    assert ev_refs[0]["page"] == 28
    assert ev_refs[0]["pages"] == [28]


# 10. BAD601 Module 3 remains insufficient
def test_10_bad601_module3_remains_insufficient() -> None:
    _, res = _run_planning(BAD601_PDF, "BAD601")
    q5 = [p for p in res.payload if p.slot_id == "module_3_Q5"][0]
    assert q5.planning_insufficient is True
    assert "module_3_Q5(a)" in res.telemetry["insufficient_l3_evidence_slots"]
    assert "module_3_Q5(b)" in res.telemetry["insufficient_l3_evidence_slots"]


# 11. BAD402 Module 2 remains insufficient
def test_11_bad402_module2_remains_insufficient() -> None:
    _, res = _run_planning(BAD402_PDF, "BAD402")
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    assert q4.planning_insufficient is True
    assert "module_2_Q4(a)" in res.telemetry["insufficient_l3_evidence_slots"]


# 12. BAD402 Module 3 remains accepted
def test_12_bad402_module3_remains_accepted() -> None:
    _, res = _run_planning(BAD402_PDF, "BAD402")
    q5 = [p for p in res.payload if p.slot_id == "module_3_Q5"][0]
    assert q5.planning_insufficient is False
    assert "module_3_Q5(a)" not in res.telemetry["insufficient_l3_evidence_slots"]


# 13. BEC714A topic-selection behavior remains intact
def test_13_bec714a_topic_selection_remains_intact() -> None:
    _, res = _run_planning(BEC714A_PDF, "BEC714A")
    assert res.telemetry["insufficient_l3_evidence_slots"] == []
    q10 = [p for p in res.payload if p.slot_id == "module_5_Q10"][0]
    assert q10.sub_part_plans[0].topic == "Effect of Altitude"
    assert q10.sub_part_plans[1].topic == "Effect of Latitude"
