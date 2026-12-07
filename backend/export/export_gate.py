"""Unified ExportGate & Canonical Digest Verification (no subQuestions vs sub_questions mismatch)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List

from backend.visuals.audit import audit_visual_asset, text_requires_visual_asset


@dataclass(frozen=True)
class ExportDecision:
    status: str  # "PASS" | "BLOCKED"
    failures: List[str]
    message: str

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def _extract_subquestions(q: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("sub_questions", "subQuestions", "subquestions"):
        val = q.get(key)
        if isinstance(val, list) and val:
            return val
    return []


def canonicalize_paper_payload(paper: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of paper structure & questions."""
    norm_mods = []
    for m_idx, mod in enumerate(paper.get("modules") or [], start=1):
        norm_qs = []
        for q_idx, q in enumerate(mod.get("questions") or [], start=1):
            norm_sqs = []
            for s_idx, sq in enumerate(_extract_subquestions(q), start=1):
                norm_sqs.append({
                    "letter": str(sq.get("letter") or sq.get("label") or chr(ord("a") + s_idx - 1)).lower(),
                    "marks": int(sq.get("marks") or 0),
                    "text": str(sq.get("text") or "").strip(),
                    "co": str(sq.get("co") or ""),
                    "bloom": str(sq.get("bloom") or ""),
                })
            norm_qs.append({
                "qNo": int(q.get("question_number") or q.get("mq_index") or q.get("mqIndex") or q_idx),
                "sub_questions": norm_sqs,
            })
        norm_mods.append({
            "module_index": int(mod.get("module_index") or mod.get("moduleIndex") or m_idx),
            "questions": norm_qs,
        })
    canonical = json.dumps(
        {
            "subject": str(paper.get("subject") or paper.get("subject_name") or ""),
            "exam_type": str(paper.get("exam_type") or ""),
            "modules": norm_mods,
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ExportGate:
    """Fail-closed export gate validating structure, marks, unresolved slots, and visual assets."""

    @classmethod
    def evaluate_dict(cls, paper: Dict[str, Any]) -> ExportDecision:
        if not isinstance(paper, dict):
            return ExportDecision("BLOCKED", ["INVALID_PAYLOAD"], "Paper payload must be a dict.")

        status_str = str(paper.get("status") or "").upper()
        if status_str in ("BLOCKED", "FAILED"):
            return ExportDecision(
                "BLOCKED",
                [f"PAPER_STATUS_{status_str}"],
                f"Export blocked: paper status is {status_str}.",
            )

        modules = paper.get("modules") or []
        if not modules:
            return ExportDecision("BLOCKED", ["EMPTY_MODULES"], "Export blocked: no modules in paper.")

        total_subquestions = 0
        for m_idx, mod in enumerate(modules, start=1):
            for q_idx, q in enumerate(mod.get("questions") or [], start=1):
                if q.get("is_unresolved") is True:
                    return ExportDecision(
                        "BLOCKED",
                        [f"UNRESOLVED_QUESTION:M{m_idx}_Q{q_idx}"],
                        f"Export blocked: question M{m_idx} Q{q_idx} is unresolved.",
                    )
                sqs = _extract_subquestions(q)
                if not sqs:
                    return ExportDecision(
                        "BLOCKED",
                        [f"EMPTY_QUESTION:M{m_idx}_Q{q_idx}"],
                        f"Export blocked: M{m_idx} Q{q_idx} has no subquestions.",
                    )
                q_marks = 0
                for s_idx, sq in enumerate(sqs, start=1):
                    total_subquestions += 1
                    txt = str(sq.get("text") or "").strip()
                    if not txt or "[UNRESOLVED" in txt:
                        return ExportDecision(
                            "BLOCKED",
                            [f"INVALID_SUBQUESTION_TEXT:M{m_idx}_Q{q_idx}_{s_idx}"],
                            f"Export blocked: empty or unresolved text at M{m_idx} Q{q_idx}.",
                        )
                    marks = sq.get("marks")
                    if not isinstance(marks, int) or marks <= 0:
                        return ExportDecision(
                            "BLOCKED",
                            [f"INVALID_MARKS:M{m_idx}_Q{q_idx}_{s_idx}"],
                            f"Export blocked: invalid marks {marks}.",
                        )
                    q_marks += marks
                    img_path = sq.get("image_path")
                    if img_path or sq.get("figure_id") or text_requires_visual_asset(txt):
                        ok_img, img_err = audit_visual_asset(img_path, expected_sha256=sq.get("image_sha256"))
                        if not ok_img:
                            return ExportDecision(
                                "BLOCKED",
                                [f"MISSING_VISUAL_ASSET:M{m_idx}_Q{q_idx}_{s_idx}:{img_err}"],
                                f"Export blocked: invalid visual asset ({img_err}).",
                            )
                expected_q_marks = q.get("marks") or q.get("totalMarks")
                if expected_q_marks and int(expected_q_marks) != q_marks:
                    return ExportDecision(
                        "BLOCKED",
                        [f"MARKS_SUM_MISMATCH:M{m_idx}_Q{q_idx}:{q_marks}!={expected_q_marks}"],
                        f"Export blocked: subpart marks ({q_marks}) != question marks ({expected_q_marks}).",
                    )

        if total_subquestions == 0:
            return ExportDecision("BLOCKED", ["EMPTY_PAPER"], "Export blocked: paper contains no subquestions.")

        return ExportDecision("PASS", [], "Export gate passed.")
