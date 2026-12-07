"""Canonical 5-Agent & Export Data Contracts (Single Source of Truth)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


CO_BLOOM_BANDS: Dict[str, Tuple[str, ...]] = {
    "CO1": ("L1", "L2"),
    "CO2": ("L2", "L3"),
    "CO3": ("L3", "L4"),
    "CO4": ("L4", "L5"),
    "CO5": ("L5", "L6"),
}


@dataclass
class AgentResult:
    success: bool
    payload: Any = None
    failure_code: Optional[str] = None
    failure_detail: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SubPartPlan:
    label: str
    marks: int
    bloom: str
    co: str
    topic: str
    evidence_texts: Tuple[str, ...] = ()
    evidence_block_ids: Tuple[Tuple[str, ...], ...] = ()
    evidence_pages: Tuple[Tuple[int, ...], ...] = ()
    visual_required: bool = False
    figure_id: Optional[str] = None
    image_path: Optional[str] = None
    figure_caption: Optional[str] = None
    image_sha256: Optional[str] = None


@dataclass
class QuestionPlan:
    slot_id: str
    module_idx: int
    module_id: str
    global_q_idx: int
    total_marks: int
    partition: List[int]
    co: str
    bloom: str
    topic: str
    sub_part_plans: List[SubPartPlan] = field(default_factory=list)
    visual_required: bool = False
    planning_insufficient: bool = False
    planning_failure_detail: Optional[str] = None


def _to_figure_url(image_path: Optional[str]) -> Optional[str]:
    if not image_path:
        return None
    norm = str(image_path).replace("\\", "/")
    marker = "/derived/"
    idx = norm.find(marker)
    if idx != -1:
        parts = norm[idx + len(marker):].split("/")
        if len(parts) >= 3 and parts[1] == "figures":
            return f"/api/figures/{parts[0]}/{parts[2]}"
    return None


@dataclass
class SubPart:
    label: str
    marks: int
    text: str
    topic: str
    solution: str
    marking_scheme: List[Dict[str, Any]]
    bloom: str
    co: str
    figure_id: Optional[str] = None
    image_path: Optional[str] = None
    figure_caption: Optional[str] = None
    image_sha256: Optional[str] = None

    def validate(self) -> Tuple[bool, Optional[str]]:
        if not self.text or not self.text.strip():
            return False, "empty subpart text"
        if self.marks <= 0:
            return False, f"invalid marks {self.marks}"
        if not self.marking_scheme:
            return False, "empty marking_scheme"
        total = sum(int(item.get("marks", 0)) for item in self.marking_scheme)
        if total != self.marks:
            return False, f"marking_scheme sum ({total}) != marks ({self.marks})"
        return True, None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "letter": self.label,
            "marks": self.marks,
            "text": self.text,
            "topic": self.topic,
            "solution": self.solution,
            "marking_scheme": list(self.marking_scheme),
            "bloom": self.bloom,
            "co": self.co,
            "figure_id": self.figure_id,
            "image_path": self.image_path,
            "image_url": _to_figure_url(self.image_path),
            "image_caption": self.figure_caption,
            "image_sha256": self.image_sha256,
        }


@dataclass
class GeneratedQuestion:
    slot_id: str
    module_idx: int
    module_id: str
    global_q_idx: int
    marks: int
    bloom: str
    co: str
    topic: str
    sub_questions: List[SubPart] = field(default_factory=list)
    references_image: bool = False
    image_path: Optional[str] = None
    figure_id: Optional[str] = None
    figure_caption: Optional[str] = None
    image_sha256: Optional[str] = None
    is_unresolved: bool = False
    failure_code: Optional[str] = None
    failure_detail: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)

    @property
    def question_text(self) -> str:
        return "\n".join(f"({sp.label}) {sp.text}" for sp in self.sub_questions)

    @property
    def solution(self) -> str:
        return "\n".join(f"({sp.label}) {sp.solution}" for sp in self.sub_questions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "module_idx": self.module_idx,
            "module_id": self.module_id,
            "question_number": self.global_q_idx,
            "mq_index": self.global_q_idx,
            "marks": self.marks,
            "bloom": self.bloom,
            "co": self.co,
            "topic": self.topic,
            "references_image": self.references_image,
            "image_path": self.image_path,
            "image_url": _to_figure_url(self.image_path),
            "figure_id": self.figure_id,
            "image_caption": self.figure_caption,
            "image_sha256": self.image_sha256,
            "is_unresolved": self.is_unresolved,
            "sub_questions": [sp.to_dict() for sp in self.sub_questions],
        }


@dataclass
class SlotFailure:
    slot_id: str
    failure_code: str
    failure_detail: str


@dataclass
class SlotVerdict:
    slot_id: str
    verdict: str  # "pass" | "fail" | "unverified"
    source: str
    reason_code: Optional[str] = None
    detail: str = ""
    affected_subparts: Tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        return self.verdict == "fail"


@dataclass
class AuditReport:
    verdicts: List[SlotVerdict] = field(default_factory=list)
    degraded_mode: bool = False
    api_calls: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class RefinementOutcome:
    slot_id: str
    resolved: bool
    tier_used: str  # "deterministic" | "llm" | "none"
    reason_in: str
    reason_out: Optional[str] = None
    detail: str = ""


@dataclass
class RefinementReport:
    outcomes: List[RefinementOutcome] = field(default_factory=list)
    repaired_questions: List[GeneratedQuestion] = field(default_factory=list)
    unresolved_slots: List[str] = field(default_factory=list)
    llm_repairs: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class QAReport:
    status: str  # "OK" | "DEGRADED" | "BLOCKED"
    planned_slots: int
    generated_slots: int
    validated_slots: int
    resolved_slots: int
    unresolved_slots: List[str] = field(default_factory=list)
    blocked_reasons: List[str] = field(default_factory=list)
    degraded_reasons: List[str] = field(default_factory=list)


@dataclass
class AgentContext:
    request: Dict[str, Any]
    blueprint: Any
    artifact: Any
    marks_split: List[List[int]]
    plans: List[QuestionPlan] = field(default_factory=list)
    questions: List[GeneratedQuestion] = field(default_factory=list)
    writing_failures: List[SlotFailure] = field(default_factory=list)
    normalization_report: Any = None
    audit_report: Optional[AuditReport] = None
    refinement_report: Optional[RefinementReport] = None
    qa_report: Optional[QAReport] = None
    unresolved_slots: List[str] = field(default_factory=list)
    telemetry: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestratorResult:
    success: bool
    paper_status: str
    questions: List[GeneratedQuestion]
    qa_report: Optional[QAReport]
    telemetry: Dict[str, Any]
    failure_code: Optional[str] = None
    failure_detail: Optional[str] = None
