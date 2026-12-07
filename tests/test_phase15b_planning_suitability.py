"""Phase 15B Focused Tests: L3 Topic Suitability & BEC714A Equation/Fragment Filtering."""

from __future__ import annotations

from backend.agents.contracts import AgentContext
from backend.agents.planning_agent import (
    PlanningAgent,
    _extract_module_topics_and_evidence,
    _supports_l3_application,
    clean_topic,
    is_valid_topic,
)
from backend.assessment.registry import resolve_blueprint
from backend.extraction.artifact import DocumentArtifact, TextBlock


def test_01_historical_timeline_only_rejected_for_l3_when_technical_exists() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb0", text="Introduction to AI", page=1, block_role="HEADING"),
        TextBlock(id="tb1", text="2. The birth of artificial intelligence (1956)", page=2, block_role="HEADING"),
        TextBlock(id="tb2", text="The birth of artificial intelligence in 1956 is associated with the Dartmouth Conference.", page=2, block_role="BODY"),
        TextBlock(id="tb3", text="Heuristic Search Algorithm", page=2, block_role="HEADING"),
        TextBlock(id="tb4", text="A* search computes path cost f(n) = g(n) + h(n) to find optimal routes.", page=2, block_role="BODY"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    # Module 2 (CO2) Q4 is L3
    q4 = [p for p in res.payload if p.slot_id == "module_2_Q4"][0]
    for sp in q4.sub_part_plans:
        assert sp.topic != "birth of artificial intelligence (1956)"
        assert "Heuristic Search Algorithm" in sp.topic


def test_02_historical_topic_with_genuine_technical_evidence_allowed_for_l3() -> None:
    ev = ("The Perceptron learning rule (1958) updates weights using formula w_new = w_old + eta * (y - y_hat) * x.",)
    assert _supports_l3_application("Perceptron learning rule (1958)", ev) is True


def test_03_conceptual_topic_without_application_evidence_not_forced_into_l3() -> None:
    ev = ("Artificial intelligence philosophy asks whether machines can exhibit conscious thought.",)
    assert _supports_l3_application("Philosophy of AI", ev) is False


def test_04_no_suitable_l3_topic_reports_insufficient_l3_evidence_explicitly() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb0", text="Introduction to AI", page=1, block_role="HEADING"),
        TextBlock(id="tb1", text="Early Dartmouth Workshop (1956)", page=2, block_role="HEADING"),
        TextBlock(id="tb2", text="Researchers met at Dartmouth College during summer 1956 to discuss AI.", page=2, block_role="BODY"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "AI"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    assert "module_2_Q4(a)" in res.telemetry["insufficient_l3_evidence_slots"]


def test_05_split_equation_across_adjacent_textblocks_rejected_preserving_evidence() -> None:
    blocks = [
        TextBlock(id="tb_1003", text="Elevation angle formula E = tan−1(42 164 − 6378 cos 60◦cos 20◦)", page=83, block_role="BODY"),
        TextBlock(id="tb_1004", text="6378 sin{cos−1(cos 60◦cos 20◦)}", page=83, block_role="HEADING"),
        TextBlock(id="tb_1010", text="Geostationary Orbit Elevation Angle", page=83, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=90, text_blocks=blocks, figures=[])
    topics, ev_texts = _extract_module_topics_and_evidence(art, 83, 83)
    assert all("sin{" not in t for t in topics)
    assert "Geostationary Orbit Elevation Angle" in topics
    assert any("42 164" in e for e in ev_texts)


def test_06_bec714a_trailing_verbs_figure_sentences_and_internet_sites_rejected() -> None:
    bad_candidates = [
        "This gives",
        "Substituting the value of rp from these equations gives",
        "Substituting the values of various parameters gives",
        "Solving this quadratic equation gives two solutions",
        "Figure 3.17 shows the point and direction of application of the two thrusts.",
        "Internet Sites",
        "The orbital period of satellite 2 is 1.54 times that of satellite 1.",
        "The apogee distance ra can be computed with the help of the following expression:",
    ]
    for c in bad_candidates:
        assert is_valid_topic(clean_topic(c)) is False, f"Expected rejection for {c!r}"


def test_07_valid_mathematical_and_technical_topics_preserved() -> None:
    good_candidates = [
        "Kepler's First Law",
        "Orbital Velocity Equation",
        "Cosine Similarity Metric",
        "L2 Regularization (Weight Decay)",
        "k-means clustering algorithm",
        "Fourier Transform Properties",
    ]
    for c in good_candidates:
        assert is_valid_topic(clean_topic(c)) is True, f"Expected acceptance for {c!r}"


def test_08_no_suitable_candidate_triggers_explicit_fallback_telemetry() -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    blocks = [
        TextBlock(id="tb1", text="This gives", page=1, block_role="BODY"),
        TextBlock(id="tb2", text="Internet Sites", page=1, block_role="HEADING"),
    ]
    art = DocumentArtifact(source_pdf_sha256="x", source_pdf_path="x.pdf", page_count=5, text_blocks=blocks, figures=[])
    ctx = AgentContext(request={"subject": "Satellite Comm"}, blueprint=cfg, artifact=art, marks_split=splits)
    res = PlanningAgent().run(ctx)
    assert len(res.telemetry["fallback_modules"]) >= 1
    assert any("Core concepts" in p.topic for p in res.payload)
