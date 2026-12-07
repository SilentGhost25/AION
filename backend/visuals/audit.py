"""Visual reference detection & physical asset auditing."""

from __future__ import annotations

import re
from typing import Optional, Tuple

from backend.extraction.artifact import validate_physical_image

IMAGE_REFERENCE_PHRASES = (
    "given figure", "given diagram", "given schematic",
    "provided figure", "provided diagram", "provided schematic",
    "shown in the figure", "shown in the diagram",
    "shown in figure", "shown in diagram",
    "refer to the figure", "refer to the diagram",
    "refer to figure", "refer to diagram",
    "figure below", "diagram below",
    "accompanying figure", "accompanying diagram",
    "illustrated in the figure", "illustrated in the diagram",
    "with reference to the figure", "with reference to the diagram",
)

_EXPLICIT_VISUAL_ASSET_RE = re.compile(
    r"\b(?:"
    r"(?:the\s+)?(?:given|provided|accompanying)\s+(?:figure|diagram|schematic|image|graph|chart|plot|circuit)"
    r"|(?:shown|illustrated|depicted)\s+in\s+(?:the\s+)?(?:figure|diagram|schematic)"
    r"|refer\s+to\s+(?:the\s+)?(?:figure|diagram|schematic)"
    r"|(?:figure|diagram|schematic)\s+(?:below|above)"
    r"|with\s+reference\s+to\s+(?:the\s+)?(?:figure|diagram|schematic)"
    r"|with\s+the\s+aid\s+of\s+(?:the\s+)?(?:given|provided)\s+(?:figure|diagram|schematic|image|graph|chart|plot|circuit)"
    r"|using\s+(?:the\s+)?(?:given|provided)\s+(?:figure|diagram|schematic|image|graph|chart|plot|circuit)"
    r"|from\s+(?:the\s+)?(?:given|provided)?\s*(?:figure|diagram|schematic)"
    r")\b",
    re.IGNORECASE,
)


def text_requires_visual_asset(text: str) -> bool:
    """Return True only when text explicitly depends on an attached figure/diagram/schematic."""
    if not text:
        return False
    return bool(_EXPLICIT_VISUAL_ASSET_RE.search(text))


def text_references_figure(text: str) -> bool:
    lower = (text or "").lower()
    return text_requires_visual_asset(text) or any(p in lower for p in IMAGE_REFERENCE_PHRASES)


def audit_visual_asset(
    image_path: Optional[str],
    expected_sha256: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    return validate_physical_image(image_path, expected_sha256=expected_sha256)
