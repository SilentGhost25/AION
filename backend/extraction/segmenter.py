"""Syllabus-driven module segmentation (N modules, department-independent)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from .artifact import DocumentArtifact

_MODULE_HEADING_RE = re.compile(r"^\s*(?:module|unit)\s*[-:]?\s*(\d+)\b[:\s-]*(.*)$", re.IGNORECASE)


@dataclass
class ModuleSegment:
    module_id: int
    title: str
    page_start: int
    page_end: int
    strategy: str


def segment_document(artifact: DocumentArtifact, target_modules: int = 5) -> List[ModuleSegment]:
    """Segment DocumentArtifact into `target_modules` ordered module spans."""
    found = {}
    for blk in artifact.text_blocks:
        first_line = (blk.text or "").splitlines()[0].strip()
        m = _MODULE_HEADING_RE.match(first_line)
        if m:
            mod_num = int(m.group(1))
            if 1 <= mod_num <= target_modules and mod_num not in found:
                title = m.group(2).strip() or f"Module {mod_num}"
                found[mod_num] = (blk.page, title)

    max_page = max(1, artifact.page_count)
    if len(found) == target_modules:
        ordered = sorted(found.items(), key=lambda x: x[0])
        segments: List[ModuleSegment] = []
        for idx, (mod_num, (p_start, title)) in enumerate(ordered):
            p_end = (ordered[idx + 1][1][0] - 1) if idx + 1 < len(ordered) else max_page
            p_end = max(p_start, p_end)
            segments.append(ModuleSegment(mod_num, title, p_start, p_end, "EXPLICIT_HEADING"))
        return segments

    # Uniform page-span fallback when explicit headings are incomplete or absent
    segments = []
    pages_per_mod = max(1.0, max_page / float(target_modules))
    for i in range(target_modules):
        p_start = min(max_page, int(round(i * pages_per_mod)) + 1)
        p_end = min(max_page, int(round((i + 1) * pages_per_mod))) if i + 1 < target_modules else max_page
        p_end = max(p_start, p_end)
        title = found[i + 1][1] if (i + 1) in found else f"Module {i + 1}"
        segments.append(ModuleSegment(i + 1, title, p_start, p_end, "PAGE_SPAN"))
    return segments
