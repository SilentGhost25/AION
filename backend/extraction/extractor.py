"""Structured PDF/TXT/DOCX extraction with SHA-256 disk caching."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from .artifact import DocumentArtifact, FigureArtifact, TextBlock

_FIGURE_CAPTION_RE = re.compile(r"(?im)^\s*(?:fig(?:ure)?\.?\s*\d+(?:\.\d+)?[:.\s-].{3,160})$")


def extract_document(source_path: Path, cache_root: Path) -> DocumentArtifact:
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")

    raw_bytes = src.read_bytes()
    pdf_sha = hashlib.sha256(raw_bytes).hexdigest()
    doc_dir = Path(cache_root) / pdf_sha[:16]
    fig_dir = doc_dir / "figures"
    cache_file = doc_dir / "artifact.json"

    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        figs = [
            FigureArtifact(**f)
            for f in cached.get("figures", [])
            if Path(f.get("image_path", "")).exists()
        ]
        blocks = [TextBlock(**b) for b in cached.get("text_blocks", [])]
        return DocumentArtifact(
            source_pdf_sha256=pdf_sha,
            source_pdf_path=str(src),
            page_count=int(cached.get("page_count", 1)),
            text_blocks=blocks,
            figures=figs,
        )

    doc_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ext = src.suffix.lower()
    blocks: List[TextBlock] = []
    figures: List[FigureArtifact] = []
    page_count = 1

    if ext == ".txt":
        txt = raw_bytes.decode("utf-8", errors="ignore")
        for idx, para in enumerate(re.split(r"\n\s*\n", txt), start=1):
            clean = para.strip()
            if clean:
                blocks.append(TextBlock(id=f"tb_{idx}", text=clean, page=1, block_role="BODY"))
    elif ext == ".docx":
        import docx
        doc = docx.Document(str(src))
        for idx, p in enumerate(doc.paragraphs, start=1):
            clean = p.text.strip()
            if clean:
                role = "HEADING" if (p.style and "heading" in p.style.name.lower()) else "BODY"
                blocks.append(TextBlock(id=f"tb_{idx}", text=clean, page=1, block_role=role))
    else:
        doc = fitz.open(str(src))
        page_count = len(doc)
        tb_counter = 0
        fig_counter = 0
        for page_idx, page in enumerate(doc, start=1):
            page_text = page.get_text("text") or ""
            captions = _FIGURE_CAPTION_RE.findall(page_text)
            for line_blk in page.get_text("blocks"):
                txt = (line_blk[4] or "").strip() if len(line_blk) >= 5 else ""
                if not txt:
                    continue
                tb_counter += 1
                is_heading = len(txt) < 90 and "\n" not in txt and (
                    txt.istitle() or re.match(r"^(?:module|unit|chapter|\d+(?:\.\d+)*)\b", txt, re.I)
                )
                blocks.append(
                    TextBlock(
                        id=f"tb_{tb_counter}",
                        text=txt,
                        page=page_idx,
                        block_role="HEADING" if is_heading else "BODY",
                    )
                )

            seen_xrefs = set()
            page_fig_idx = 0
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    base_img = doc.extract_image(xref)
                    img_bytes = base_img.get("image")
                    w = int(base_img.get("width", 0))
                    h = int(base_img.get("height", 0))
                    if not img_bytes or w < 120 or h < 80:
                        continue
                    fig_counter += 1
                    img_ext = base_img.get("ext", "png")
                    img_path = fig_dir / f"fig_p{page_idx}_{fig_counter}.{img_ext}"
                    img_path.write_bytes(img_bytes)
                    caption = (
                        captions[page_fig_idx].strip()
                        if page_fig_idx < len(captions)
                        else f"Diagram from page {page_idx}"
                    )
                    page_fig_idx += 1
                    figures.append(
                        FigureArtifact(
                            id=f"fig_{fig_counter}",
                            page=page_idx,
                            caption=caption,
                            image_path=str(img_path),
                            image_sha256=hashlib.sha256(img_bytes).hexdigest(),
                            width=w,
                            height=h,
                        )
                    )
                except Exception:
                    continue
        doc.close()

    cache_payload = {
        "source_pdf_sha256": pdf_sha,
        "page_count": page_count,
        "text_blocks": [vars(b) for b in blocks],
        "figures": [vars(f) for f in figures],
    }
    cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    return DocumentArtifact(
        source_pdf_sha256=pdf_sha,
        source_pdf_path=str(src),
        page_count=page_count,
        text_blocks=blocks,
        figures=figures,
    )
