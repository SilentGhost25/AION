"""
Unit tests for pedagogically weighted dynamic marking scheme exemplars.
Verifies exact mark summation, criteria counts, and VTU-compliant weighting.
"""

import json
import re
import pytest
from unittest.mock import MagicMock

from core.generation.agents.prompts import (
    build_dynamic_exemplar_section,
    _generate_pedagogical_marking_scheme,
    build_subpart_prompt,
)


@pytest.mark.parametrize(
    "marks,expected_criteria_count",
    [
        (1, 1),
        (2, 1),
        (4, 2),
        (6, 2),  # 4 + 2
        (8, 3),  # 3 + 3 + 2
        (10, 3), # 4 + 4 + 2
        (7, 3),  # 3 + 3 + 1
        (12, 3), # 4 + 4 + 4
        (14, 3), # 4 + 4 + 6
    ],
)
def test_dynamic_exemplar_weights_and_exact_sum(marks, expected_criteria_count):
    sp = MagicMock(label="a", bloom="L3", marks=marks, topic="Pipelining", visual_required=False)
    section = build_dynamic_exemplar_section(sp)

    assert '"bloom_verb_used":' in section
    # Extract compliant JSON block from exemplar
    match = re.search(r"COMPLIANT:\s*({.*})", section)
    assert match, "Compliant JSON missing from exemplar section"
    data = json.loads(match.group(1))

    total = sum(c["marks"] for c in data["marking_scheme"])
    assert total == marks, f"Exemplar criteria sum ({total}) != target marks ({marks})"
    assert len(data["marking_scheme"]) == expected_criteria_count
    for c in data["marking_scheme"]:
        assert c["marks"] >= 1
        assert len(c["criterion"]) >= 3


def test_pedagogical_marking_scheme_direct_bounds():
    """Verify internal partitioning for 1M, 2M, 4M, 6M, 8M, 10M."""
    # 1M: single 1-mark criterion
    m1 = _generate_pedagogical_marking_scheme(1, "L1")
    assert len(m1) == 1
    assert m1[0]["marks"] == 1

    # 2M: single 2-mark criterion
    m2 = _generate_pedagogical_marking_scheme(2, "L1")
    assert len(m2) == 1
    assert m2[0]["marks"] == 2

    # 4M: 2 + 2
    m4 = _generate_pedagogical_marking_scheme(4, "L2")
    assert len(m4) == 2
    assert sum(c["marks"] for c in m4) == 4

    # 6M: 4 + 2
    m6 = _generate_pedagogical_marking_scheme(6, "L2")
    assert len(m6) == 2
    assert m6[0]["marks"] == 4
    assert m6[1]["marks"] == 2
    assert sum(c["marks"] for c in m6) == 6

    # 8M: 4 + 2 + 2
    m8 = _generate_pedagogical_marking_scheme(8, "L3")
    assert len(m8) == 3
    assert m8[0]["marks"] == 4
    assert m8[1]["marks"] == 2
    assert m8[2]["marks"] == 2
    assert sum(c["marks"] for c in m8) == 8

    # 10M: 4 + 4 + 2
    m10 = _generate_pedagogical_marking_scheme(10, "L3")
    assert len(m10) == 3
    assert m10[0]["marks"] == 4
    assert m10[1]["marks"] == 4
    assert m10[2]["marks"] == 2
    assert sum(c["marks"] for c in m10) == 10


def test_prompt_attempt_1_enforces_strict_json_and_operative_verb_guidance():
    """Verify Attempt 1 prompt includes mandatory JSON format and operative verb rule."""
    plan = MagicMock(slot_id="m1_Q1", concept_neighborhood=None, evidence_blocks=[])
    sp_plan = MagicMock(
        label="a",
        bloom="L2",
        marks=6,
        topic="Cache Memory",
        visual_required=False,
        evidence_blocks=[],
        co="CO1",
    )

    prompt = build_subpart_prompt(plan, sp_plan, strict_json=False)

    # 1. Strict JSON mandate must be present on Attempt 1
    assert "Return ONLY a valid, raw JSON object" in prompt
    assert "Do not include any conversational preamble" in prompt

    # 2. Operative verb clarity must be present
    assert "operative bloom verb" in prompt.lower() or "operative verb rule" in prompt.lower()
