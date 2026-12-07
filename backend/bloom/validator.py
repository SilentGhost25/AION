"""
Department-independent Bloom's Taxonomy Validator & Cognitive Demand Evaluator.
"""

from __future__ import annotations

import re
from typing import Dict, FrozenSet, Optional, Set, Tuple


BLOOM_VERB_LEVEL_MAP: Dict[str, FrozenSet[str]] = {
    "L1": frozenset({"define", "list", "state", "identify", "name", "recall", "recognize", "recognise", "enumerate"}),
    "L2": frozenset({"explain", "describe", "summarize", "summarise", "illustrate", "classify", "interpret", "discuss", "outline"}),
    "L3": frozenset({"apply", "calculate", "compute", "solve", "demonstrate", "determine", "implement", "use", "construct", "derive", "show", "find"}),
    "L4": frozenset({"analyze", "analyse", "compare", "contrast", "differentiate", "distinguish", "examine", "investigate", "categorize", "categorise", "trace"}),
    "L5": frozenset({"evaluate", "assess", "justify", "critique", "recommend", "select", "prioritize", "prioritise", "appraise", "judge", "validate", "defend"}),
    "L6": frozenset({"design", "formulate", "create", "develop", "propose", "architect", "synthesize", "synthesise", "devise", "generate", "build", "invent"}),
}

_L4_EVALUATION_PHRASES_RE = re.compile(
    r"\b(?:advantages\s+and\s+disadvantages|which\s+is\s+better|justify\s+(?:why|which)|recommend|defend|critique)\b",
    re.IGNORECASE,
)

_META_LANGUAGE_RE = re.compile(
    r"\b(?:from\s+the\s+(?:source|notes)|provided\s+notes|uploaded\s+document|source\s+material|based\s+on\s+the\s+provided|according\s+to\s+the\s+notes|ideal\s+answer|marking\s+scheme|grading\s+rubrics?)\b",
    re.IGNORECASE,
)
_ANSWER_LEAK_RE = re.compile(
    r"\b(?:the\s+answer\s+is|correct\s+answer|model\s+answer|which\s+yields|the\s+result\s+is)\b|(?:^|\s)(?:answer|solution)\s*:",
    re.IGNORECASE,
)
_MULTI_SLOT_RE = re.compile(
    r"(?:^|\s)(?:\([a-d]\)|Question\s+\d+\b|Q\d+[:.\s])|\bOR\b(?=\s+(?:\([a-d]\)|Q\d+))",
)
_PRONOUN_OPENER_RE = re.compile(r"^(?:It|This|That|These|Those|They|Them|Such)\b")
_SIBLING_REF_RE = re.compile(
    r"\b(?:with\s+reference\s+to\s+\([a-d]\)|from\s+part\s+\([a-d]\)|using\s+your\s+answer\s+from\s+\([a-d]\)|extending\s+the\s+above\b)",
    re.IGNORECASE,
)
_CALENDAR_TRIVIA_RE = re.compile(
    r"\b(?:number\s+of\s+years\s+between|years\s+between)\b.*\b(?:19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)


def check_vtu_question_hygiene(text: str, marks: int) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Enforce AION VTU structuring & hygiene regulations adapted for API-only generation:
    - No meta-language / syllabus-source leaks or answer leaks
    - No embedded multi-slot / nested subpart markers
    - Sibling independence (no referring-pronoun openers or cross-references to other subparts)
    - Character bounds (15..600 chars for <=6M, 15..800 chars for >6M)
    - No trivial calendar-year subtraction questions
    """
    stripped = (text or "").strip()
    if len(stripped) < 15 or len(stripped.split()) < 3:
        return False, "QUESTION_TOO_SHORT", "Question must be at least 15 characters and 3 words."
    max_chars = 800 if int(marks or 0) <= 6 else 1000
    if len(stripped) > max_chars:
        return False, "QUESTION_TOO_LONG", f"Question exceeds {max_chars} chars for {marks} marks ({len(stripped)} chars)."
    if _META_LANGUAGE_RE.search(stripped):
        return False, "META_LANGUAGE_LEAK", "Question must not contain meta-language ('from the notes', 'uploaded document', etc.)."
    if _ANSWER_LEAK_RE.search(stripped):
        return False, "ANSWER_LEAK", "Question must not leak the answer or solution."
    if _PRONOUN_OPENER_RE.match(stripped) or _SIBLING_REF_RE.search(stripped):
        return False, "SIBLING_INTERCONNECTED", "Subpart must be independently answerable without referring-pronoun openers or '(a)' cross-references."
    if _MULTI_SLOT_RE.search(stripped):
        return False, "MULTI_SLOT_CONTAMINATION", "Subpart must not embed '(a)', '(b)', 'Question N', or 'OR' markers."
    if _CALENDAR_TRIVIA_RE.search(stripped):
        return False, "TRIVIAL_ARITHMETIC", "Question must test engineering/conceptual rigor rather than calendar-year subtraction."
    return True, None, None

_EQUIVALENTS: Dict[str, str] = {
    "analyse": "analyze",
    "summarise": "summarize",
    "recognise": "recognize",
    "categorise": "categorize",
    "prioritise": "prioritize",
    "synthesise": "synthesize",
}

_ALL_CANONICAL_VERBS: FrozenSet[str] = frozenset().union(*BLOOM_VERB_LEVEL_MAP.values())

_SKIP_PREFIX_RE = re.compile(
    r"^(?:"
    r"with\s+reference\s+to\s+the\s+(?:given|provided)\s+(?:figure|diagram|schematic),?\s*"
    r"|referring\s+to\s+the\s+(?:given|provided)\s+(?:figure|diagram|schematic),?\s*"
    r"|using\s+the\s+(?:given|provided)\s+(?:figure|diagram|schematic),?\s*"
    r"|given\s+[^,]{3,80},\s*"
    r")",
    re.IGNORECASE,
)


def get_canonical_verbs(level: str) -> FrozenSet[str]:
    lvl = str(level or "").strip().upper()
    return BLOOM_VERB_LEVEL_MAP.get(lvl, frozenset())


def first_meaningful_word(text: str) -> str:
    raw = (text or "").strip()
    if re.match(r"^given\b", raw, re.IGNORECASE):
        for m in re.finditer(r",\s*([A-Za-z]+)", raw):
            cand = m.group(1).lower()
            if cand in _ALL_CANONICAL_VERBS or _EQUIVALENTS.get(cand, cand) in _ALL_CANONICAL_VERBS:
                return cand
    cleaned = _SKIP_PREFIX_RE.sub("", raw)
    m = re.match(r"([A-Za-z]+)", cleaned)
    return m.group(1).lower() if m else ""


def classify_verb(verb: str) -> Optional[str]:
    v = _EQUIVALENTS.get(verb.lower().strip(), verb.lower().strip())
    for lvl, verbs in BLOOM_VERB_LEVEL_MAP.items():
        if v in verbs or verb.lower().strip() in verbs:
            return lvl
    return None


def is_exact_slot_compliant(text: str, target_bloom: str) -> Tuple[bool, str]:
    target = str(target_bloom or "").strip().upper()
    allowed = get_canonical_verbs(target)
    if not allowed:
        return False, f"Unknown Bloom level {target!r}"
    first = first_meaningful_word(text)
    if not first:
        return False, "No leading verb found"
    if first in allowed or _EQUIVALENTS.get(first, first) in allowed:
        return True, first
    detected = classify_verb(first)
    return False, f"Opening verb {first!r} maps to {detected or 'UNKNOWN'}, expected {target}"


def validate_singular_directive(text: str) -> Tuple[bool, Optional[str]]:
    """Reject multi-directive combinations like 'define X and explain Y' or 'apply X to determine Y'."""
    lower = (text or "").lower()
    # Check 'apply/use X to <verb> Y'
    m_to = re.search(r"\b(apply|use)\b.{1,80}?\bto\s+([a-z]+)\b", lower)
    if m_to and m_to.group(2) in _ALL_CANONICAL_VERBS and m_to.group(2) != m_to.group(1):
        return False, f"Multiple directives detected ({m_to.group(1)!r} combined with {m_to.group(2)!r})"
    # Check '<verb1> ... and <verb2>'
    m_and = re.search(r"\b([a-z]+)\b.{1,90}?\band\s+(?:also\s+)?([a-z]+)\b", lower)
    if m_and:
        v1, v2 = m_and.group(1), m_and.group(2)
        if v1 in _ALL_CANONICAL_VERBS and v2 in _ALL_CANONICAL_VERBS and v1 != v2:
            # Allow 'compare and contrast' as single L4 idiom
            if not (v1 == "compare" and v2 == "contrast"):
                return False, f"Multiple directives detected ({v1!r} combined with {v2!r})"
    return True, None


def evaluate_cognitive_demand(text: str, target_bloom: str) -> Tuple[str, Optional[str]]:
    """
    Department-independent Layer 2 semantic cognitive demand evaluator.
    Returns ('PASS' | 'FAIL' | 'INDETERMINATE', detail).
    """
    stripped = (text or "").strip()
    words = stripped.split()
    if len(words) < 3:
        return "FAIL", "Question text is too short or incomplete."

    target = str(target_bloom or "L2").strip().upper()
    lower = stripped.lower()
    first = first_meaningful_word(stripped)

    # Definitional veneer check
    if target in ("L2", "L3", "L4", "L5", "L6"):
        if re.search(r"\b(?:analyze|analyse|evaluate|design|create|apply|calculate|determine)\s+(?:the\s+)?(?:definition|meaning)\s+of\b", lower):
            return "FAIL", f"Definitional veneer in {target} slot."
        if re.search(r"\b(?:evaluate|assess)\s+the\s+role\s+of\b", lower):
            return "FAIL", "Descriptive veneer: 'evaluate the role of' is L2, not L5."

    if target in ("L4", "L5", "L6") and first in (BLOOM_VERB_LEVEL_MAP["L1"] | BLOOM_VERB_LEVEL_MAP["L2"]):
        return "FAIL", f"Lower-order verb {first!r} used in {target} slot."
    if target in ("L5", "L6") and first in BLOOM_VERB_LEVEL_MAP["L3"]:
        return "FAIL", f"Procedural verb {first!r} used in {target} slot."

    if target == "L3":
        has_numbers = bool(re.search(r"\d+", stripped))
        has_givens = bool(re.search(
            r"\b(?:given|using|for\s+the\s+(?:following|given)|formula\w*|equations?|parameters?|values?|data|dataset|matrix|matrices|circuit|beam|load|velocity|altitude|frequency|voltage|current|stress|pressure|temperature|rate)\b",
            lower,
        ))
        if len(words) < 5 or not (has_numbers or has_givens):
            return "INDETERMINATE", "L3 question lacks concrete scenario givens, numerical parameters, or domain inputs."
        return "PASS", None

    if target == "L4":
        if _L4_EVALUATION_PHRASES_RE.search(stripped):
            return "FAIL", "L4 slot contains L5 evaluation phrasing ('recommend', 'justify why/which', 'critique', 'advantages and disadvantages')."
        has_analysis = bool(re.search(
            r"\b(?:between|compare|contrast|versus|vs\.?|trade-offs?|relationship|impacts?|effects?|differences?|causes?|mechanisms?|behavior|behaviour|efficiency|performance|stability|sensitivity|constraints?|factors?)\b",
            lower,
        ))
        if len(words) < 5 or not has_analysis:
            return "INDETERMINATE", "L4 question lacks comparative dimensions, trade-offs, or structural relationships."
        return "PASS", None

    if target == "L5":
        has_criteria = bool(re.search(
            r"\b(?:against|criteria|trade-offs?|suitability|merits|limitations|requirements?|effectiveness|feasibility|reliability|efficiency|under\s+(?:high|low|varying|the))\b",
            lower,
        ))
        if len(words) < 5 or not has_criteria:
            return "INDETERMINATE", "L5 question lacks explicit evaluation criteria, requirements, or trade-off context."
        return "PASS", None

    if target == "L6":
        has_design_ctx = bool(re.search(
            r"\b(?:satisfying|constraints?|specifications?|requirements?|custom|architecture|system\s+for|model\s+for|protocol|scheme\s+to|algorithm\s+to|framework|controller)\b",
            lower,
        ))
        if len(words) < 5 or not has_design_ctx:
            return "INDETERMINATE", "L6 question lacks explicit design constraints, specifications, or system requirements."
        return "PASS", None

    return "PASS", None
