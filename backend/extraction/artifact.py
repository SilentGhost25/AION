"""Canonical Document, TextBlock, and Figure contracts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image


@dataclass
class TextBlock:
    id: str
    text: str
    page: int
    block_role: str = "BODY"
    heading_level: Optional[int] = None


@dataclass
class FigureArtifact:
    id: str
    page: int
    caption: str
    image_path: str
    image_sha256: str
    width: int = 0
    height: int = 0


@dataclass
class DocumentArtifact:
    source_pdf_sha256: str
    source_pdf_path: str
    page_count: int
    text_blocks: List[TextBlock] = field(default_factory=list)
    figures: List[FigureArtifact] = field(default_factory=list)
    module_segments: List[Any] = field(default_factory=list) if False else field(default_factory=list)


def validate_physical_image(
    image_path: Optional[str],
    expected_sha256: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    if not image_path:
        return False, "missing_path"
    p = Path(image_path)
    if not p.exists() or not p.is_file():
        return False, "file_not_found"
    raw = p.read_bytes()
    if not raw:
        return False, "empty_file"
    if expected_sha256:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            return False, "sha256_mismatch"
    try:
        with Image.open(p) as img:
            img.verify()
    except Exception:
        return False, "corrupt_image"
    return True, None
