"""Syllabus-driven, department-independent PlanningAgent."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from backend.extraction.segmenter import segment_document
from backend.visuals.audit import audit_visual_asset

from .contracts import (
    CO_BLOOM_BANDS,
    AgentContext,
    AgentResult,
    QuestionPlan,
    SubPartPlan,
)

_NON_TECHNICAL_TOPICS: Set[str] = {
    "further reading", "glossary", "references", "bibliography",
    "appendix", "index", "table of contents", "contents",
    "alternative solution", "review questions", "exercises",
    "practice problems", "summary", "preface", "acknowledgements",
    "solution", "answer", "example", "note", "notes", "usn", "vtu",
    "internet sites", "web links", "further study", "online resources",
}

_PERMITTED_VTU_PARTITIONS: Dict[int, Tuple[Tuple[int, ...], ...]] = {
    10: ((6, 4), (4, 6), (5, 5), (7, 3), (3, 7), (10,)),
    20: ((8, 6, 6), (6, 8, 6), (6, 6, 8), (10, 10), (7, 7, 6), (20,)),
}

_VISUAL_DISCOURAGED_RE = re.compile(
    r"^(?:definition|introduction|overview|history|list|terminology|nomenclature|summary)\b",
    re.IGNORECASE,
)


def _is_substantive_diagram(image_path: Optional[str]) -> bool:
    """Reject narrow/shallow equation or text-strip screenshots; keep genuine diagrams."""
    if not image_path:
        return False
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            w, h = im.size
            if w < 220 or h < 220:
                return False
            aspect = w / float(h)
            if not (0.4 <= aspect <= 2.4):
                return False
            gray = im.convert("L")
            bbox = gray.point(lambda v: 0 if v > 245 else 255).getbbox()
            if not bbox:
                return False
            cropped = gray.crop(bbox)
            cw, ch = cropped.size
            if cw < 150 or ch < 150:
                return False
            gpx = list(cropped.getdata())
            white_rows = sum(1 for y in range(ch) if all(gpx[y * cw + x] > 245 for x in range(cw)))
            # Text/equation screenshots have >= 25% blank horizontal rows between lines
            return (white_rows / float(ch)) < 0.26
    except Exception:
        return True


def clean_topic(raw: str) -> str:
    t = str(raw or "").strip()
    t = re.sub(r"^(?:[▪•→◆■\*\-\d\.\)\s\uf0b7]+|o\s+)", "", t).strip()
    t = re.split(r",\s*(?:where|which|that|who|when)\b", t, flags=re.IGNORECASE)[0].strip()
    t = t.rstrip(",;:.- ")
    t = re.sub(r"\s*(?:\(?\s*cont(?:d|inued)?[\.…]{0,3}\s*\)?|[…\.]{2,})\s*$", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"^(?:solution|example|note)[:\s-]+", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"(?<=[A-Za-z]{4})\d{1,4}$", "", t).strip()
    if t.lower().startswith("the "):
        t = t[4:].strip()
    return t[:110].strip()


_COURSE_CODE_PREFIX_RE = re.compile(r"^[A-Z]{2,6}\d{2,4}[A-Z]?\b")
_EQUATION_NOISE_RE = re.compile(r"[=<>±×÷]|^\s*[A-Za-z]\s*=|(?<!\d)(?!(?:19|20)\d{2}\s*[–\-]\s*(?:19|20)\d{2})\d+\s*[*/+\-]\s*\d+")
_YEAR_RANGE_RE = re.compile(r"\(\s*\d{4}(?:\s*[–\-]\s*(?:\d{2,4}|present))?\s*\)", re.IGNORECASE)


_TRAILING_FRAGMENT_RE = re.compile(
    r"\b(?:in|of|for|to|with|by|from|and|or|the|a|an|if|when|that|which|where|as|at|on|into|"
    r"gives|yields|becomes|equals|shows|states|implies|obtains|therefore|hence|thus|however)$",
    re.IGNORECASE,
)
_LEADING_CONTINUATION_RE = re.compile(
    r"^(?:[,;:\.\)\]]+|(?:and|or|but|because|with|which|that|where|when|while|since|so|as|to|of|for|from|by|at|on|into|"
    r"suppose|assuming|therefore|hence|thus|however|this\s+(?:gives|shows|means|implies)|note\s+that)\b)",
    re.IGNORECASE,
)
_MID_SENTENCE_CONTINUATION_RE = re.compile(
    r"\b(?:and\s+because|because\s+it|sometimes\s+being)\b|"
    r"\b(?:because|which|that)\s+(?:it|they|is|are|was|were|takes|can|may|will)\b",
    re.IGNORECASE,
)
_FIGURE_SENTENCE_RE = re.compile(r"^fig(?:ure)?\.?\s*\d+", re.IGNORECASE)
_WORKED_EXAMPLE_PROSE_RE = re.compile(
    r"\b(?:gives\s+two\s+solutions|is\s+\d+(?:\.\d+)?\s+times\s+that\s+of|can\s+be\s+computed\s+with\s+the\s+help\s+of|"
    r"cannot\s+be\s+\d+)\b|\.\s*(?:therefore|hence|thus)\b",
    re.IGNORECASE,
)
_SYMBOLIC_EXPR_RE = re.compile(
    r"(?:[◦°]|cos−1|sin−1|tan−1|\b(?:sin|cos|tan)\s*[\{\(\[]\s*(?:cos|sin|tan|\d))",
    re.IGNORECASE,
)
_L3_QUANTITATIVE_STRUCT_RE = re.compile(
    r"[=×÷√∑]|"
    r"\b(?:equation|formula|given\s+by|compute|calculate|derive|orbital\s+period|time\s+period)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:km|m/s|km/s|hz|khz|mhz|ghz|db|ms|kbps|mbps|%)\b",
    re.IGNORECASE,
)
_L3_PROCEDURAL_STRUCT_RE = re.compile(
    r"\b(?:algorithm|pseudocode|step\s*\d+|update\s+rule|bellman|a\*\s+search|bfs|dfs|"
    r"minimax|alpha-beta|backpropagation|gradient\s+descent|bayes(?:'s|\s+rule)|"
    r"utility\s+function|decision\s+theory|path\s+cost|state\s+space|"
    r"agent\s+function|percept\s+sequence|peas\s+(?:description|specification))\b",
    re.IGNORECASE,
)
_HISTORICAL_NARRATIVE_RE = re.compile(
    r"\bthe\s+period\s+from\s+\d{4}\s+to\b",
    re.IGNORECASE,
)
_HISTORICAL_EVENT_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:century|era|history|historical|founded|invented|coined)\b",
    re.IGNORECASE,
)
_PROCEDURAL_LEADIN_RE = re.compile(
    r"\b(?:here(?:'s|\s+is)\s+how\s+it\s+works|steps?\s+(?:to|for|are|involved)|procedure|workflow|algorithm)\b",
    re.IGNORECASE,
)
_TECH_EXECUTION_VERBS_RE = re.compile(
    r"\b(?:split|partition|slice|divide|treat|train|test|validate|compute|calculate|average|evaluate|"
    r"iterate|repeat|update|initialize|predict|apply|measure|fit|compare|select|estimate|fold|sample|"
    r"tune|optimize|classify|cluster|extract|transform|normalize|aggregate|score)\b",
    re.IGNORECASE,
)
_NON_MERGE_BOUNDARY_RE = re.compile(
    r"^(?:problem\s+\d+|example\s+\d+|exercise\s+\d+|module\s+\d+|unit\s+\d+|chapter\s+\d+|"
    r"references|bibliography|further\s+reading|summary|appendix)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _EvidenceItem:
    text: str
    block_ids: Tuple[str, ...]
    pages: Tuple[int, ...]
    is_reconstructed: bool = False
    heading: str = ""


def _normalize_for_matching(text: str) -> str:
    """Normalize Unicode compatibility forms (e.g., mathematical bold) for matching only."""
    norm = unicodedata.normalize("NFKC", str(text or ""))
    # Split CamelCase identifiers (e.g., TotalError -> Total Error) for token matching
    norm = re.sub(r"([a-z])([A-Z])", r"\1 \2", norm)
    return norm


def _tokenize_for_matching(text: str) -> Set[str]:
    norm = _normalize_for_matching(text).lower()
    tokens = set(re.findall(r"[a-z0-9]+", norm))
    # Also include pure alpha stems when digits are attached (e.g., bias2 -> bias)
    tokens.update(w for w in re.findall(r"[a-z]{2,}", norm))
    return tokens


def _has_structured_technical_procedure(text_norm: str) -> bool:
    """Return True if text describes a genuine multi-step technical procedure (not a generic/historical list)."""
    if not text_norm or _HISTORICAL_EVENT_RE.search(text_norm):
        return False
    step_nums = [int(m.group(1)) for m in re.finditer(r"(?:^|[\s•\(])(\d{1,2})\.\s+[A-Za-z]", text_norm)]
    if len(step_nums) < 2:
        return False
    # Check sequential progression starting at 1 (1, 2, ...)
    seq_len = 0
    expected = 1
    for n in step_nums:
        if n == expected:
            seq_len += 1
            expected += 1
    if seq_len < 2:
        return False
    if seq_len == 2 and not _PROCEDURAL_LEADIN_RE.search(text_norm):
        return False
    distinct_verbs = {v.lower() for v in _TECH_EXECUTION_VERBS_RE.findall(text_norm)}
    return len(distinct_verbs) >= 2


def _is_split_equation_block(prev_blk: Any, blk: Any) -> bool:
    """Detect if `blk` is a continuation of a mathematical equation from `prev_blk` on the same page."""
    if prev_blk is None or getattr(prev_blk, "page", None) != getattr(blk, "page", None):
        return False
    prev_txt = (getattr(prev_blk, "text", "") or "").strip()
    cur_txt = (getattr(blk, "text", "") or "").strip()
    if not prev_txt or not cur_txt:
        return False
    prev_has_open_eq = ("=" in prev_txt and len(prev_txt) <= 120) or bool(re.search(r"(?:tan−1|cos−1|sin−1|√)\s*$", prev_txt))
    cur_looks_math = bool(re.match(r"^(?:\d[\d\s]*[A-Za-z\{\(\[]|[+\-−×÷*/=]|\(?[A-Za-z]\s*[=+\-])", cur_txt)) or bool(_SYMBOLIC_EXPR_RE.search(cur_txt))
    return prev_has_open_eq and cur_looks_math


def _supports_l3_application(topic: str, ev_texts: Tuple[str, ...]) -> bool:
    """Return True only if topic + evidence provide actual L3 procedural or quantitative structure."""
    primary_raw = f"{topic} " + (ev_texts[0] if ev_texts else "")
    combined_raw = f"{topic} " + " ".join(ev_texts)
    primary = _normalize_for_matching(primary_raw)
    combined = _normalize_for_matching(combined_raw)

    # Historical timeline headings must have genuine quantitative/procedural structure in primary evidence
    if _YEAR_RANGE_RE.search(topic) or _HISTORICAL_NARRATIVE_RE.search(primary):
        return bool(_L3_QUANTITATIVE_STRUCT_RE.search(primary) or _L3_PROCEDURAL_STRUCT_RE.search(primary))

    # Heading-only syllabus stubs (no extracted body text) remain eligible if topic is non-historical
    if ev_texts and all(str(e).startswith("Syllabus content from pages ") for e in ev_texts):
        return True

    if _L3_QUANTITATIVE_STRUCT_RE.search(combined) or _L3_PROCEDURAL_STRUCT_RE.search(combined):
        return True

    return _has_structured_technical_procedure(combined)


def is_valid_topic(topic: str) -> bool:
    if not topic or len(topic) < 4:
        return False
    stripped = topic.strip()
    low = stripped.lower()
    if low in _NON_TECHNICAL_TOPICS:
        return False
    if low.startswith(("hence,", "therefore,", "thus,", "however,", "module ", "unit ", "chapter ", "executed ", "answer any", "refer to ", "see problem", "see example", "please note", "shifted ")):
        return False
    if low.endswith(("following parameters", "following factors", "following steps")):
        return False
    if re.search(r"\b(?:problem|example|exercise|equation|eq\.?)\s+\d+(?:\.\d+)*\b", low):
        return False
    if re.search(r"\b(?:is|are|was|were|equals)\s+\d+(?:\.\d+)?$", low):
        return False
    if "http://" in low or "https://" in low or "www." in low:
        return False
    if stripped.endswith(("?", "!")) or _COURSE_CODE_PREFIX_RE.match(stripped) or _EQUATION_NOISE_RE.search(stripped):
        return False
    if _SYMBOLIC_EXPR_RE.search(stripped) or _FIGURE_SENTENCE_RE.match(stripped) or _WORKED_EXAMPLE_PROSE_RE.search(stripped):
        return False
    if _LEADING_CONTINUATION_RE.match(stripped) or _TRAILING_FRAGMENT_RE.search(low) or _MID_SENTENCE_CONTINUATION_RE.search(low):
        return False
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", topic) if len(w) >= 2]
    # Reject single generic lowercase words (e.g., "learning"), while allowing multi-word headings or technical acronyms
    if len(words) < 2 and not topic.isupper():
        return False
    alpha_chars = sum(1 for c in topic if c.isalpha())
    if alpha_chars < max(4, int(len(topic) * 0.45)):
        return False
    return True


def _select_evidence_items_for_topic(
    topic: str,
    ev_items: List[_EvidenceItem],
    offset: int,
    discourage_block_ids: Optional[Set[Tuple[str, ...]]] = None,
) -> Tuple[_EvidenceItem, ...]:
    if not ev_items:
        return ()
    tokens = {w for w in _tokenize_for_matching(topic) if len(w) > 2}
    topic_norm = clean_topic(topic).lower()
    use_penalty = bool(discourage_block_ids) and len(ev_items) > 3
    if tokens:
        def _score(item: Tuple[int, _EvidenceItem]) -> Tuple[int, int, int]:
            idx, it = item
            h_norm = clean_topic(it.heading).lower() if it.heading else ""
            exact_heading = 1 if (h_norm and h_norm == topic_norm) else 0
            h_overlap = len(tokens & _tokenize_for_matching(it.heading)) if it.heading else 0
            body_overlap = len(tokens & _tokenize_for_matching(it.text))
            substantive = 1 if (len(it.text) > 85 or "\n" in it.text) else 0
            overlap_penalty = 6 if (use_penalty and it.block_ids and it.block_ids in discourage_block_ids) else 0
            # Prefer exact/strong heading match + substantive body over accidental token overlap or bare heading stubs
            return (exact_heading * 10 + h_overlap * 3 + body_overlap + substantive * 4 - overlap_penalty, h_overlap, -idx)

        scored = sorted(enumerate(ev_items), key=_score, reverse=True)
        top = [it for _, it in scored[:3]]
        if top:
            return tuple(top)
    start = (offset * 2) % len(ev_items)
    rotated = ev_items[start:] + ev_items[:start]
    return tuple(rotated[:3])


def _select_evidence_for_topic(topic: str, ev_texts: List[str], offset: int) -> Tuple[str, ...]:
    items = [_EvidenceItem(text=t, block_ids=(), pages=()) for t in ev_texts]
    return tuple(it.text for it in _select_evidence_items_for_topic(topic, items, offset))


def _can_merge_procedural_block(
    cur_text: str,
    cur_page: int,
    next_blk: Any,
    next_step_num: int,
) -> bool:
    """Return True if `next_blk` is an adjacent continuation of an active numbered procedure."""
    if getattr(next_blk, "block_role", "BODY") == "HEADING":
        return False
    nxt_page = getattr(next_blk, "page", None)
    if nxt_page is None or abs(int(nxt_page) - int(cur_page)) > 1:
        return False
    nxt_txt = (getattr(next_blk, "text", "") or "").strip()
    if not nxt_txt or _NON_MERGE_BOUNDARY_RE.match(nxt_txt):
        return False
    # Never merge short standalone headings or bibliography-like lines
    if len(nxt_txt) < 15 and not re.search(rf"\b{next_step_num}\.\s+", nxt_txt):
        return False
    if re.search(rf"(?:^|\s){next_step_num}\.\s+[A-Za-z]", nxt_txt):
        return True
    # Allow mid-sentence continuation only when cur_text ended mid-phrase (no terminal punctuation)
    cur_tail = cur_text.rstrip()
    ends_mid_sentence = bool(cur_tail) and cur_tail[-1] not in ".!?:;"
    if ends_mid_sentence and len(nxt_txt) <= 260 and not nxt_txt.startswith("•"):
        return True
    return False


def _extract_module_topics_and_evidence_items(
    artifact, p_start: int, p_end: int
) -> Tuple[List[str], List[_EvidenceItem]]:
    topics: List[str] = []
    seen: Set[str] = set()
    ev_items: List[_EvidenceItem] = []
    prev_blk = None
    current_heading = ""

    module_blocks = [
        blk for blk in artifact.text_blocks
        if p_start <= blk.page <= p_end and (blk.text or "").strip()
    ]

    i = 0
    while i < len(module_blocks):
        blk = module_blocks[i]
        txt = (blk.text or "").strip()
        is_heading_like = (blk.block_role == "HEADING" or (len(txt) <= 85 and "\n" not in txt)) and not _is_split_equation_block(prev_blk, blk)

        if is_heading_like:
            cand = clean_topic(txt)
            if is_valid_topic(cand):
                current_heading = cand
                if cand.lower() not in seen:
                    seen.add(cand.lower())
                    topics.append(cand)

        if len(txt) >= 40:
            # Check if this block starts a numbered procedural sequence (step 1.) in BODY text
            has_step_1 = blk.block_role != "HEADING" and bool(re.search(r"(?:^|[\s•\(])1\.\s+[A-Za-z]", txt))
            if has_step_1 and not _NON_MERGE_BOUNDARY_RE.match(txt):
                merged_parts = [txt]
                block_ids = [str(getattr(blk, "id", "") or "")]
                pages = [int(blk.page)]
                last_page = int(blk.page)
                # Track highest sequential step seen so far
                seen_steps = [int(m.group(1)) for m in re.finditer(r"(?:^|[\s•\(])(\d{1,2})\.\s+[A-Za-z]", txt)]
                next_step = max(seen_steps) + 1 if seen_steps else 2
                j = i + 1
                while j < len(module_blocks) and len(" ".join(merged_parts)) < 1200:
                    nxt = module_blocks[j]
                    if not _can_merge_procedural_block(merged_parts[-1], last_page, nxt, next_step):
                        break
                    nxt_txt = (nxt.text or "").strip()
                    merged_parts.append(nxt_txt)
                    block_ids.append(str(getattr(nxt, "id", "") or ""))
                    if int(nxt.page) not in pages:
                        pages.append(int(nxt.page))
                    last_page = int(nxt.page)
                    nxt_steps = [int(m.group(1)) for m in re.finditer(r"(?:^|[\s•\(])(\d{1,2})\.\s+[A-Za-z]", nxt_txt)]
                    if nxt_steps:
                        next_step = max(next_step, max(nxt_steps) + 1)
                    j += 1

                if len(merged_parts) > 1:
                    combined_txt = " ".join(merged_parts)[:1200]
                    ev_items.append(
                        _EvidenceItem(
                            text=combined_txt,
                            block_ids=tuple(bid for bid in block_ids if bid),
                            pages=tuple(pages),
                            is_reconstructed=True,
                            heading=current_heading,
                        )
                    )
                    prev_blk = module_blocks[j - 1]
                    i = j
                    continue

            ev_items.append(
                _EvidenceItem(
                    text=txt[:500],
                    block_ids=(str(getattr(blk, "id", "") or ""),) if getattr(blk, "id", None) else (),
                    pages=(int(blk.page),),
                    is_reconstructed=False,
                    heading=current_heading,
                )
            )

        prev_blk = blk
        i += 1

    # Fallback: extract key noun-like phrases from body text if headings are sparse
    if len(topics) < 4:
        for item in ev_items[:12]:
            first_sent = re.split(r"[.!?]", item.text)[0].strip()
            cand = clean_topic(first_sent[:80])
            if is_valid_topic(cand) and cand.lower() not in seen:
                seen.add(cand.lower())
                topics.append(cand)
                if len(topics) >= 6:
                    break

    if not topics:
        topics = [f"Core concepts (pages {p_start}-{p_end})"]
    else:
        # Prefer substantive technical topics over historical year-annotated bullets
        tech = [t for t in topics if not _YEAR_RANGE_RE.search(t)]
        hist = [t for t in topics if _YEAR_RANGE_RE.search(t)]
        if len(tech) >= 4:
            topics = tech
        elif tech:
            topics = tech + hist
    if not ev_items:
        ev_items = [_EvidenceItem(text=f"Syllabus content from pages {p_start}-{p_end}.", block_ids=(), pages=())]
    return topics, ev_items


def _extract_module_topics_and_evidence(artifact, p_start: int, p_end: int) -> Tuple[List[str], List[str]]:
    topics, ev_items = _extract_module_topics_and_evidence_items(artifact, p_start, p_end)
    return topics, [it.text for it in ev_items]


class PlanningAgent:
    name = "planning"

    def run(self, context: AgentContext) -> AgentResult:
        spec = context.blueprint.spec
        artifact = context.artifact
        segments = getattr(artifact, "module_segments", None) or segment_document(
            artifact, target_modules=spec.module_count
        )
        setattr(artifact, "module_segments", segments)

        # Group valid figures by module page span
        figs_by_mod: Dict[int, list] = {seg.module_id: [] for seg in segments}
        for fig in getattr(artifact, "figures", []) or []:
            ok, _ = audit_visual_asset(fig.image_path, expected_sha256=fig.image_sha256)
            if not ok or not _is_substantive_diagram(fig.image_path):
                continue
            for seg in segments:
                if seg.page_start <= fig.page <= seg.page_end:
                    figs_by_mod[seg.module_id].append(fig)
                    break

        plans: List[QuestionPlan] = []
        used_topics: Set[str] = set()
        global_q_idx = 0
        fallback_modules: List[int] = []
        insufficient_l3_slots: List[str] = []

        for seg in segments:
            mod_idx = seg.module_id
            mod_id = f"module_{mod_idx}"
            co = f"CO{min(mod_idx, spec.co_count)}"
            band = CO_BLOOM_BANDS.get(co, ("L2", "L3"))
            topics, ev_items = _extract_module_topics_and_evidence_items(artifact, seg.page_start, seg.page_end)
            if len(topics) == 1 and topics[0].startswith("Core concepts (pages "):
                fallback_modules.append(mod_idx)
            mod_figs = figs_by_mod.get(mod_idx, [])

            # VTU OR-pair structural parity: ensure both slots in a module share the same partition & max_subparts
            mod_partitions = []
            for q_in_mod in range(spec.questions_per_module):
                part = tuple(int(m) for m in context.marks_split[global_q_idx + q_in_mod])
                total_q_m = sum(part)
                permitted = _PERMITTED_VTU_PARTITIONS.get(total_q_m)
                if permitted and part not in permitted:
                    part = permitted[0]
                if len(part) > (2 if total_q_m == 10 else 3):
                    part = (6, 4) if total_q_m == 10 else (8, 6, 6)
                mod_partitions.append(part)
            if len(mod_partitions) >= 2 and mod_partitions[0] != mod_partitions[1]:
                # Enforce identical OR-pair partition within the module
                mod_partitions[1] = mod_partitions[0]

            mod_visual_used = False
            for q_in_mod in range(spec.questions_per_module):
                global_q_idx += 1
                slot_id = f"{mod_id}_Q{global_q_idx}"
                partition = list(mod_partitions[q_in_mod])
                q_bloom = band[min(q_in_mod, len(band) - 1)]

                slot_l3_insufficient = False
                slot_used_ev_keys: Set[Tuple[str, ...]] = set()
                sp_plans: List[SubPartPlan] = []
                for sp_i, sp_marks in enumerate(partition):
                    lbl = chr(ord("a") + sp_i)
                    # Pick distinct topic per subpart; for L3, require application/quantitative evidence when available
                    chosen_topic = None
                    if q_bloom == "L3":
                        for t in topics:
                            ev_cand_items = _select_evidence_items_for_topic(t, ev_items, global_q_idx + sp_i)
                            ev_cand = tuple(it.text for it in ev_cand_items)
                            if t.lower() not in used_topics and _supports_l3_application(t, ev_cand):
                                chosen_topic = t
                                used_topics.add(t.lower())
                                break
                        if chosen_topic is None:
                            for t in topics:
                                ev_cand_items = _select_evidence_items_for_topic(t, ev_items, global_q_idx + sp_i)
                                ev_cand = tuple(it.text for it in ev_cand_items)
                                if _supports_l3_application(t, ev_cand):
                                    chosen_topic = t
                                    break
                        if chosen_topic is None:
                            slot_l3_insufficient = True
                            insufficient_l3_slots.append(f"{slot_id}({lbl})")

                    if chosen_topic is None:
                        for t in topics:
                            if t.lower() not in used_topics:
                                chosen_topic = t
                                used_topics.add(t.lower())
                                break
                    if chosen_topic is None:
                        chosen_topic = topics[(global_q_idx + sp_i) % len(topics)]

                    # Attach at most 1 visual per module; do not attach unnecessary visuals to L1/L2 slots
                    attach_fig = None
                    if (
                        context.request.get("include_visuals", True)
                        and not mod_visual_used
                        and sp_i == 0
                        and mod_figs
                        and q_bloom not in ("L1", "L2")
                        and (q_in_mod == 1 or not _VISUAL_DISCOURAGED_RE.search(chosen_topic))
                    ):
                        attach_fig = mod_figs[0]
                        mod_visual_used = True

                    selected_items = _select_evidence_items_for_topic(
                        chosen_topic,
                        ev_items,
                        global_q_idx + sp_i,
                        discourage_block_ids=slot_used_ev_keys,
                    )
                    for it in selected_items:
                        if it.block_ids:
                            slot_used_ev_keys.add(it.block_ids)
                    sp_plans.append(
                        SubPartPlan(
                            label=lbl,
                            marks=int(sp_marks),
                            bloom=q_bloom,
                            co=co,
                            topic=chosen_topic,
                            evidence_texts=tuple(it.text for it in selected_items),
                            evidence_block_ids=tuple(it.block_ids for it in selected_items),
                            evidence_pages=tuple(it.pages for it in selected_items),
                            visual_required=attach_fig is not None,
                            figure_id=attach_fig.id if attach_fig else None,
                            image_path=attach_fig.image_path if attach_fig else None,
                            figure_caption=attach_fig.caption if attach_fig else None,
                            image_sha256=attach_fig.image_sha256 if attach_fig else None,
                        )
                    )

                plans.append(
                    QuestionPlan(
                        slot_id=slot_id,
                        module_idx=mod_idx,
                        module_id=mod_id,
                        global_q_idx=global_q_idx,
                        total_marks=sum(partition),
                        partition=list(partition),
                        co=co,
                        bloom=q_bloom,
                        topic=sp_plans[0].topic,
                        sub_part_plans=sp_plans,
                        visual_required=any(sp.visual_required for sp in sp_plans),
                        planning_insufficient=slot_l3_insufficient,
                        planning_failure_detail=(
                            f"Module {mod_idx} lacks sufficient L3 procedural or quantitative evidence for {slot_id}."
                            if slot_l3_insufficient
                            else None
                        ),
                    )
                )

        return AgentResult(
            success=True,
            payload=plans,
            telemetry={
                "plans_count": len(plans),
                "visual_count": sum(1 for p in plans if p.visual_required),
                "fallback_modules": fallback_modules,
                "insufficient_l3_evidence_slots": insufficient_l3_slots,
            },
        )
