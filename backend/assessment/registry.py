"""
Department-independent VTU Assessment Blueprint Registry.

Loads structural exam specifications and permitted mark partitions from JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_BLUEPRINTS_DIR = Path(__file__).resolve().parent / "blueprints"


@dataclass(frozen=True)
class PaperSpec:
    exam_type: str
    module_count: int
    questions_per_module: int
    marks_per_question: int
    co_count: int
    duration: str
    max_marks: int
    default_splits: Tuple[int, ...]

    @property
    def total_questions(self) -> int:
        return self.module_count * self.questions_per_module


@dataclass(frozen=True)
class AssessmentBlueprintConfig:
    scheme_id: str
    exam_type: str
    total_marks_per_question: int
    permitted_partitions: Tuple[Tuple[int, ...], ...]
    max_subparts: int
    spec: PaperSpec


class AssessmentRegistry:
    """Thread-safe, JSON-backed VTU blueprint registry."""

    def __init__(self, blueprints_dir: Path = _BLUEPRINTS_DIR) -> None:
        self._configs: Dict[Tuple[str, str], AssessmentBlueprintConfig] = {}
        for json_file in sorted(blueprints_dir.glob("*.json")):
            scheme_id = json_file.stem.upper()
            raw = json.loads(json_file.read_text(encoding="utf-8"))
            for exam_key, entry in (raw.get("exam_specs") or {}).items():
                et = str(entry.get("exam_type") or exam_key).strip().upper()
                spec = PaperSpec(
                    exam_type=et,
                    module_count=int(entry["module_count"]),
                    questions_per_module=int(entry["questions_per_module"]),
                    marks_per_question=int(entry["marks_per_question"]),
                    co_count=int(entry.get("co_count", entry["module_count"])),
                    duration=str(entry.get("duration", "90 Minutes")),
                    max_marks=int(entry["max_marks"]),
                    default_splits=tuple(int(x) for x in entry.get("default_splits", [entry["marks_per_question"]])),
                )
                perms = tuple(tuple(int(x) for x in p) for p in entry.get("permitted_partitions", []))
                cfg = AssessmentBlueprintConfig(
                    scheme_id=scheme_id,
                    exam_type=et,
                    total_marks_per_question=spec.marks_per_question,
                    permitted_partitions=perms,
                    max_subparts=int(entry.get("max_subparts", 3)),
                    spec=spec,
                )
                self._configs[(scheme_id, et)] = cfg

    def get(self, exam_type: str, scheme_id: str = "VTU_2022_NEP") -> AssessmentBlueprintConfig:
        norm_scheme = str(scheme_id or "VTU_2022_NEP").strip().upper()
        norm_exam = str(exam_type or "IAT1").strip().upper()
        if norm_exam in ("IA", "IAT", "IAT-1", "CIE", "MID"):
            norm_exam = "IAT1"
        elif norm_exam in ("IAT-2",):
            norm_exam = "IAT2"
        key = (norm_scheme, norm_exam)
        if key not in self._configs:
            raise KeyError(f"No blueprint registered for scheme={norm_scheme!r}, exam_type={norm_exam!r}")
        return self._configs[key]


_DEFAULT_REGISTRY = AssessmentRegistry()


def resolve_blueprint(
    exam_type: str = "IAT1",
    scheme_id: str = "VTU_2022_NEP",
    marks_split: Optional[List[List[int]]] = None,
) -> Tuple[AssessmentBlueprintConfig, List[List[int]]]:
    cfg = _DEFAULT_REGISTRY.get(exam_type=exam_type, scheme_id=scheme_id)
    spec = cfg.spec
    if marks_split:
        if len(marks_split) != spec.total_questions:
            raise ValueError(
                f"marks_split length ({len(marks_split)}) != total_questions ({spec.total_questions})"
            )
        for idx, part in enumerate(marks_split, start=1):
            if sum(part) != spec.marks_per_question:
                raise ValueError(
                    f"Q{idx} marks_split {part} sums to {sum(part)}, expected {spec.marks_per_question}"
                )
        splits = [list(map(int, p)) for p in marks_split]
    else:
        splits = [list(spec.default_splits) for _ in range(spec.total_questions)]
    return cfg, splits
