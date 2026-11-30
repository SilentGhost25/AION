"""
Catalog of real-world failing, edge-case, and boundary LLM outputs for Attempt-1 regression testing.
Used to establish baseline rejection categories and ensure fixes eliminate genuine defects without
weakening validation standards.
"""

from typing import Dict, Any

BASELINE_FIXTURES: Dict[str, Dict[str, Any]] = {
    "loose_json_fence": {
        "description": "Model wraps JSON in markdown code fences (```json ... ```)",
        "raw": (
            "```json\n"
            "{\n"
            '  "text": "Explain the working principle of a synchronous motor with neat sketch.",\n'
            '  "solution": "A synchronous motor operates on the principle of magnetic interlocking between stator rotating magnetic field and rotor poles.",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "Working principle and magnetic interlocking", "marks": 4},\n'
            '    {"criterion": "Neat sketch with labeled parts", "marks": 2}\n'
            "  ],\n"
            '  "bloom_verb_used": "explain",\n'
            '  "references_image": false\n'
            "}\n"
            "```"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category_pre_fix": None,  # _parse_response handles clean fences
    },
    "preamble_conversational": {
        "description": "Model emits conversational introductory text before JSON payload",
        "raw": (
            "Here is the requested university examination subpart question adhering to VTU guidelines:\n"
            "{\n"
            '  "text": "Discuss the internal architecture of the 8086 microprocessor.",\n'
            '  "solution": "The 8086 internal architecture consists of two independent units: the Bus Interface Unit (BIU) and the Execution Unit (EU).",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "BIU and EU functional block description", "marks": 4},\n'
            '    {"criterion": "Segment registers and instruction queue details", "marks": 2}\n'
            "  ],\n"
            '  "bloom_verb_used": "discuss",\n'
            '  "references_image": false\n'
            "}"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category_pre_fix": "INVALID_JSON",  # Fails JSON decoding if not parsed cleanly
    },
    "ambiguous_multiple_json": {
        "description": "Model outputs two separate JSON candidate objects; must fail closed",
        "raw": (
            "{\n"
            '  "text": "Explain option A.",\n'
            '  "solution": "Sol A.",\n'
            '  "marking_scheme": [{"criterion": "C1", "marks": 6}],\n'
            '  "bloom_verb_used": "explain"\n'
            "}\n"
            "Or alternatively:\n"
            "{\n"
            '  "text": "Explain option B.",\n'
            '  "solution": "Sol B.",\n'
            '  "marking_scheme": [{"criterion": "C2", "marks": 6}],\n'
            '  "bloom_verb_used": "explain"\n'
            "}"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category": "INVALID_JSON",  # Must strictly fail closed on ambiguity
    },
    "arithmetic_drift_unjustified": {
        "description": "Marking scheme criteria sum is 5 marks for a 6-mark slot; must fail closed without tampering",
        "raw": (
            "{\n"
            '  "text": "Explain the concept of virtual memory and demand paging in modern OS.",\n'
            '  "solution": "Virtual memory maps virtual addresses to physical frames using page tables.",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "Virtual memory concept", "marks": 3},\n'
            '    {"criterion": "Demand paging mechanism", "marks": 2}\n'
            "  ],\n"
            '  "bloom_verb_used": "explain",\n'
            '  "references_image": false\n'
            "}"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category": "MARKING_SCHEME_SUM",  # Must fail closed, never silently fabricated to 6
    },
    "introductory_phrase_valid": {
        "description": "Question starts with introductory prepositional clause but valid operative Bloom verb",
        "raw": (
            "{\n"
            '  "text": "With reference to the memory hierarchy, discuss the role and operation of cache memory.",\n'
            '  "solution": "Cache memory acts as a high-speed buffer between CPU and primary RAM to exploit spatial and temporal locality.",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "Principle of spatial and temporal locality", "marks": 3},\n'
            '    {"criterion": "L1, L2, L3 cache hierarchy operation", "marks": 3}\n'
            "  ],\n"
            '  "bloom_verb_used": "discuss",\n'
            '  "references_image": false\n'
            "}"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category": None,  # Valid operative verb, should pass validation cleanly
    },
    "bloom_verb_compound_directive": {
        "description": "Model combines multiple directives ('Describe X and explain Y'); must fail closed",
        "raw": (
            "{\n"
            '  "text": "Describe virtual memory and explain the complete address translation procedure.",\n'
            '  "solution": "Virtual memory definition and page table translation walk.",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "Description of virtual memory", "marks": 2},\n'
            '    {"criterion": "Address translation walk", "marks": 4}\n'
            "  ],\n"
            '  "bloom_verb_used": "describe",\n'
            '  "references_image": false\n'
            "}"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category": "MULTIPLE_DIRECTIVES",  # Must fail closed under singular directive rule
    },
    "bloom_level_mismatch_l1_for_l2": {
        "description": "Model uses L1 verb ('define') for an L2 slot ('explain', 'describe')",
        "raw": (
            "{\n"
            '  "text": "Define virtual memory and demand paging in modern OS.",\n'
            '  "solution": "Definition of virtual memory.",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "Definition of virtual memory", "marks": 6}\n'
            "  ],\n"
            '  "bloom_verb_used": "define",\n'
            '  "references_image": false\n'
            "}"
        ),
        "target_marks": 6,
        "target_bloom": "L2",
        "expected_category": "BLOOM_LEVEL_MISMATCH",  # Verb level differs from target level
    },
    "bloom_verb_mismatch": {
        "description": "Model claims 'explain' in bloom_verb_used but text opening verb is 'calculate'",
        "raw": (
            "{\n"
            '  "text": "Calculate the page fault rate given 1000 memory references and 15 page faults.",\n'
            '  "solution": "Fault rate = 15 / 1000 = 0.015 or 1.5%.",\n'
            '  "marking_scheme": [\n'
            '    {"criterion": "Formula and substitution", "marks": 2},\n'
            '    {"criterion": "Final computed percentage", "marks": 2}\n'
            "  ],\n"
            '  "bloom_verb_used": "explain",\n'
            '  "references_image": false\n'
            "}"
        ),
        "target_marks": 4,
        "target_bloom": "L2",
        "expected_category": "BLOOM_VERB_MISMATCH",  # Must fail closed on verb discrepancy
    },
}
