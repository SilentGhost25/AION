"""Semantic sibling & cross-slot question deduplication."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

_STOP_WORDS: Set[str] = {
    "a", "an", "the", "in", "on", "at", "of", "for", "to", "from", "by",
    "with", "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "its", "their", "this", "that", "these", "those", "as", "into", "between",
    "how", "what", "why", "when", "where", "which", "explain", "define",
    "describe", "state", "analyse", "analyze", "evaluate", "design", "apply",
    "calculate", "determine", "compare", "contrast", "given", "using",
    "diagram", "figure", "reference", "system", "model", "satellite",
}


def _content_tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) > 2 and w not in _STOP_WORDS}


def _leading_verb(text: str) -> str:
    m = re.match(r"^\s*(?:with\s+reference\s+to[^,]*,\s*)?([a-z]+)", (text or "").lower())
    return m.group(1) if m else ""


def jaccard_similarity(text_a: str, text_b: str) -> float:
    ta = _content_tokens(text_a)
    tb = _content_tokens(text_b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def is_semantic_duplicate(
    candidate: str,
    existing_texts: Iterable[str],
    threshold: float = 0.65,
) -> Tuple[bool, Optional[str]]:
    """
    Return (True, matched_text) if candidate is an exact or paraphrased duplicate
    of an existing question, while allowing distinct cognitive tasks on a shared topic.
    """
    cand_norm = re.sub(r"\s+", " ", (candidate or "").strip().lower())
    cand_verb = _leading_verb(candidate)
    for prev in existing_texts:
        prev_norm = re.sub(r"\s+", " ", (prev or "").strip().lower())
        if not prev_norm:
            continue
        if cand_norm == prev_norm:
            return True, prev
        sim = jaccard_similarity(candidate, prev)
        prev_verb = _leading_verb(prev)
        # Near-identical wording (>=0.80) is always duplicate; >=0.65 with same cognitive verb is duplicate
        if sim >= 0.80 or (sim >= threshold and cand_verb == prev_verb):
            return True, prev
    return False, None


def audit_paper_duplicates(questions: List[object]) -> List[str]:
    """Return list of duplicate defect codes across siblings and cross-question pairs."""
    defects: List[str] = []
    seen_all: List[Tuple[str, str]] = []  # (slot_label, text)

    for q in questions:
        slot_id = getattr(q, "slot_id", "?")
        sps = getattr(q, "sub_questions", []) or []
        sibling_texts: List[str] = []
        for sp in sps:
            lbl = getattr(sp, "label", "a")
            txt = getattr(sp, "text", "") or ""
            is_dup_sib, _ = is_semantic_duplicate(txt, sibling_texts, threshold=0.60)
            if is_dup_sib:
                defects.append(f"DUPLICATE_SIBLING:{slot_id}({lbl})")
            sibling_texts.append(txt)

            for prev_key, prev_txt in seen_all:
                is_dup_cross, _ = is_semantic_duplicate(txt, [prev_txt], threshold=0.75)
                if is_dup_cross:
                    defects.append(f"CROSS_SLOT_DUPLICATE:{prev_key}_vs_{slot_id}({lbl})")
                    break
            seen_all.append((f"{slot_id}({lbl})", txt))

    return defects
