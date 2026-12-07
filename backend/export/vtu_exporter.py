"""VTU-format DOCX and ReportLab PDF Exporters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .math_norm import add_math_runs_to_docx_paragraph, render_math_for_reportlab


def _register_unicode_fonts() -> tuple[str, str, str]:
    """Register a Unicode TTF font family for Greek/math symbols in PDF; fallback to Helvetica."""
    candidates = [
        ("ArialUni", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\ariali.ttf"),
        ("SegoeUIUni", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\segoeuii.ttf"),
    ]
    for fam, reg_p, bold_p, ital_p in candidates:
        if Path(reg_p).exists():
            try:
                if fam not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(fam, reg_p))
                    b_name = f"{fam}-Bold"
                    i_name = f"{fam}-Italic"
                    pdfmetrics.registerFont(TTFont(b_name, bold_p if Path(bold_p).exists() else reg_p))
                    pdfmetrics.registerFont(TTFont(i_name, ital_p if Path(ital_p).exists() else reg_p))
                    pdfmetrics.registerFontFamily(fam, normal=fam, bold=b_name, italic=i_name, boldItalic=b_name)
                return fam, f"{fam}-Bold", f"{fam}-Italic"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"


def _safe_filename(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", val or "Paper").strip("_") or "Paper"


def _format_simple_figure_caption(raw_caption: Any, q_num: Any, sub_label: str) -> str:
    """Return a clean exam-style figure label without textbook figure/problem numbers."""
    fig_tag = f"Figure {q_num}{sub_label}"
    cap = str(raw_caption or "").strip()
    # Strip textbook prefixes like 'Figure 2.23', 'Fig. 3.1:', etc.
    cap = re.sub(r"^\s*fig(?:ure)?\.?\s*\d+(?:\.\d+)*\s*[:.\-\u2013\u2014]?\s*", "", cap, flags=re.IGNORECASE).strip()
    if (
        not cap
        or re.match(r"^(?:diagram\s+from\s+page\s+\d+|figure\s+for\s+(?:problem|example)|for\s+(?:problem|example))\b", cap, re.IGNORECASE)
        or re.search(r"\b(?:problem|example|exercise)\s+\d+(?:\.\d+)*\b", cap, re.IGNORECASE)
    ):
        return fig_tag
    if len(cap) > 70:
        cap = cap[:67].rstrip(" ,;:-") + "..."
    return f"{fig_tag}: {cap}"


def _subqs(q: Dict[str, Any]) -> List[Dict[str, Any]]:
    return q.get("sub_questions") or q.get("subQuestions") or q.get("subquestions") or []


def _compute_coverages(paper: Dict[str, Any]) -> tuple[Dict[str, int], Dict[str, int]]:
    co_counts: Dict[str, int] = {f"CO{i}": 0 for i in range(1, 6)}
    mod_counts: Dict[str, int] = {}
    total = 0
    for idx, mod in enumerate(paper.get("modules") or [], start=1):
        m_key = str(mod.get("module_index") or idx)
        mod_counts[m_key] = 0
        for q in mod.get("questions") or []:
            for sq in _subqs(q):
                total += 1
                mod_counts[m_key] += 1
                co = str(sq.get("co") or f"CO{min(idx, 5)}").upper()
                co_counts[co] = co_counts.get(co, 0) + 1
    if total == 0:
        return {k: 0 for k in co_counts}, {k: 0 for k in mod_counts}
    co_pct = {k: round((v * 100) / total) for k, v in co_counts.items()}
    mod_pct = {k: round((v * 100) / total) for k, v in mod_counts.items()}
    return co_pct, mod_pct


def export_pdf(paper: Dict[str, Any], out_dir: Path, filename: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    subj = _safe_filename(str(paper.get("subject_name") or paper.get("subject") or "VTU_Paper"))
    pid = _safe_filename(str(paper.get("paper_id") or "latest"))
    out_path = out_dir / (filename or f"{subj}_{pid}.pdf")

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    font_reg, font_bold, font_ital = _register_unicode_fonts()
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("VTUTitle", parent=styles["Normal"], fontName=font_bold, fontSize=12, alignment=1, spaceAfter=2)
    sub_s = ParagraphStyle("VTUSub", parent=styles["Normal"], fontName=font_bold, fontSize=10, alignment=1, spaceAfter=6)
    cell_s = ParagraphStyle("VTUCell", parent=styles["Normal"], fontName=font_reg, fontSize=9, leading=11.5)
    cell_b = ParagraphStyle("VTUCellB", parent=styles["Normal"], fontName=font_bold, fontSize=9, leading=11.5)
    center_b = ParagraphStyle("VTUCenterB", parent=cell_b, alignment=1)
    center_s = ParagraphStyle("VTUCenter", parent=cell_s, alignment=1)
    note_s = ParagraphStyle("VTUNote", parent=styles["Normal"], fontName=font_ital, fontSize=9, spaceBefore=6, spaceAfter=6)
    sec_s = ParagraphStyle("VTUSec", parent=styles["Normal"], fontName=font_bold, fontSize=10, spaceBefore=8, spaceAfter=4)

    exam_type = str(paper.get("exam_type") or "IAT1").upper()
    exam_title = {
        "IAT1": "INTERNAL ASSESSMENT TEST - I",
        "IAT2": "INTERNAL ASSESSMENT TEST - II",
        "SEE": "SEMESTER END EXAMINATION",
    }.get(exam_type, exam_type)

    story: List[Any] = [
        Paragraph("VISVESVARAYA TECHNOLOGICAL UNIVERSITY / INSTITUTION", title_s),
        Paragraph(str(paper.get("department") or "Department of Engineering"), sub_s),
        Paragraph(exam_title, sub_s),
    ]

    meta_rows = [
        [
            Paragraph("<b>Course Title:</b>", cell_s),
            Paragraph(str(paper.get("subject_name") or paper.get("subject") or ""), cell_s),
            Paragraph("<b>Course Code:</b>", cell_s),
            Paragraph(str(paper.get("subject_code") or ""), cell_s),
        ],
        [
            Paragraph("<b>Semester:</b>", cell_s),
            Paragraph(str(paper.get("semester") or ""), cell_s),
            Paragraph("<b>Max. Marks:</b>", cell_s),
            Paragraph(str(paper.get("max_marks") or 50), cell_s),
        ],
        [
            Paragraph("<b>Duration:</b>", cell_s),
            Paragraph(str(paper.get("duration") or "90 Minutes"), cell_s),
            Paragraph("<b>Date / Time:</b>", cell_s),
            Paragraph("As Scheduled", cell_s),
        ],
    ]
    meta_tbl = Table(meta_rows, colWidths=[28 * mm, 66 * mm, 28 * mm, 60 * mm])
    meta_tbl.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_tbl)
    marks_per_q = 20 if exam_type == "SEE" else 10
    story.append(Paragraph(f"Note: Answer ONE full question from each module. Each full question carries {marks_per_q} marks.", note_s))

    q_rows: List[List[Any]] = [[
        Paragraph("Q.No", center_b),
        Paragraph("Part", center_b),
        Paragraph("Question Description", cell_b),
        Paragraph("Marks", center_b),
        Paragraph("CO", center_b),
        Paragraph("RBT", center_b),
    ]]
    table_styles = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#334155")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]

    row_idx = 0
    for m_idx, mod in enumerate(paper.get("modules") or [], start=1):
        row_idx += 1
        q_rows.append([Paragraph(f"<b>MODULE - {m_idx}</b>", center_b), "", "", "", "", ""])
        table_styles.append(("SPAN", (0, row_idx), (-1, row_idx)))
        table_styles.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#CBD5E1")))

        qs = mod.get("questions") or []
        for q_pos, q in enumerate(qs):
            if q_pos > 0:
                row_idx += 1
                q_rows.append([Paragraph("<b>OR</b>", center_b), "", "", "", "", ""])
                table_styles.append(("SPAN", (0, row_idx), (-1, row_idx)))
                table_styles.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#F8FAFC")))
            q_num = q.get("question_number") or q.get("mq_index") or ((m_idx - 1) * 2 + q_pos + 1)
            for s_pos, sq in enumerate(_subqs(q)):
                row_idx += 1
                desc_flow: List[Any] = [Paragraph(render_math_for_reportlab(str(sq.get("text") or "")), cell_s)]
                img_path = sq.get("image_path")
                if img_path and Path(img_path).exists():
                    try:
                        rl_img = RLImage(str(img_path), width=65 * mm, height=42 * mm, kind="proportional")
                        desc_flow.append(Spacer(1, 3))
                        desc_flow.append(rl_img)
                        if sq.get("image_caption"):
                            sub_lbl = str(sq.get("letter") or sq.get("label") or "a")
                            simple_cap = _format_simple_figure_caption(sq.get("image_caption"), q_num, sub_lbl)
                            desc_flow.append(Paragraph(f"<i>{simple_cap}</i>", cell_s))
                    except Exception:
                        pass
                q_rows.append([
                    Paragraph(f"<b>Q{q_num}</b>" if s_pos == 0 else "", center_b),
                    Paragraph(f"<b>({sq.get('letter') or sq.get('label') or 'a'})</b>", center_b),
                    desc_flow,
                    Paragraph(str(sq.get("marks") or ""), center_s),
                    Paragraph(str(sq.get("co") or f"CO{min(m_idx, 5)}"), center_s),
                    Paragraph(str(sq.get("bloom") or "L2"), center_s),
                ])

    q_tbl = Table(q_rows, colWidths=[14 * mm, 13 * mm, 113 * mm, 14 * mm, 14 * mm, 14 * mm], repeatRows=1)
    q_tbl.setStyle(TableStyle(table_styles))
    story.append(q_tbl)

    # CO Mapping + Coverage Tables
    cos = paper.get("courseOutcomes") or [f"Course Outcome {i}" for i in range(1, 6)]
    story.append(Paragraph("Course Outcomes (COs) Mapping:", sec_s))
    co_rows = [[Paragraph("<b>CO Code</b>", center_b), Paragraph("<b>Course Outcome Description</b>", cell_b)]]
    for idx, co_txt in enumerate(cos[:5], start=1):
        co_rows.append([Paragraph(f"<b>CO{idx}</b>", center_b), Paragraph(str(co_txt), cell_s)])
    co_tbl = Table(co_rows, colWidths=[24 * mm, 158 * mm])
    co_tbl.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
    ]))
    story.append(co_tbl)

    co_pct, mod_pct = _compute_coverages(paper)
    story.append(Paragraph("Percentage of CO Coverage:", sec_s))
    co_cov_tbl = Table(
        [
            [Paragraph("<b>Course Outcomes</b>", cell_b)] + [Paragraph(f"<b>{k}</b>", center_b) for k in co_pct],
            [Paragraph("<b>Percentage</b>", cell_b)] + [Paragraph(f"{v}%", center_s) for v in co_pct.values()],
        ],
        colWidths=[42 * mm] + [28 * mm] * len(co_pct),
    )
    co_cov_tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9"))]))
    story.append(co_cov_tbl)

    story.append(Paragraph("Percentage of Syllabus Coverage:", sec_s))
    mod_cov_tbl = Table(
        [
            [Paragraph("<b>Modules Covered</b>", cell_b)] + [Paragraph(f"<b>{k}</b>", center_b) for k in mod_pct],
            [Paragraph("<b>Percentage</b>", cell_b)] + [Paragraph(f"{v}%", center_s) for v in mod_pct.values()],
        ],
        colWidths=[42 * mm] + [28 * mm] * len(mod_pct),
    )
    mod_cov_tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9"))]))
    story.append(mod_cov_tbl)

    # Examiner Answer Key & Scheme of Valuation Appendix
    story.append(PageBreak())
    story.append(Paragraph("EXAMINER ANSWER KEY & SCHEME OF VALUATION", title_s))
    for m_idx, mod in enumerate(paper.get("modules") or [], start=1):
        story.append(Paragraph(f"MODULE {m_idx} ANSWER KEY & RUBRIC", sec_s))
        for q_pos, q in enumerate(mod.get("questions") or []):
            q_num = q.get("question_number") or q.get("mq_index") or ((m_idx - 1) * 2 + q_pos + 1)
            for sq in _subqs(q):
                lbl = sq.get("letter") or sq.get("label") or "a"
                story.append(Paragraph(f"<b>Q{q_num} ({lbl}) [Marks: {sq.get('marks')} | {sq.get('co')} | {sq.get('bloom')}]</b>", cell_b))
                story.append(Paragraph(render_math_for_reportlab(str(sq.get("text") or "")), cell_s))
                story.append(Paragraph(f"<b>Model Solution:</b> {render_math_for_reportlab(str(sq.get('solution') or ''))}", cell_s))
                scheme = sq.get("marking_scheme") or []
                if scheme:
                    s_rows = [[Paragraph("<b>Criterion</b>", cell_b), Paragraph("<b>Marks</b>", center_b)]]
                    for item in scheme:
                        s_rows.append([Paragraph(str(item.get("criterion") or ""), cell_s), Paragraph(f"{item.get('marks')}M", center_s)])
                    s_tbl = Table(s_rows, colWidths=[152 * mm, 30 * mm])
                    s_tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0"))]))
                    story.append(s_tbl)
                story.append(Spacer(1, 5))

    doc.build(story)
    return out_path


def _shade_cell(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def export_docx(paper: Dict[str, Any], out_dir: Path, filename: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    subj = _safe_filename(str(paper.get("subject_name") or paper.get("subject") or "VTU_Paper"))
    pid = _safe_filename(str(paper.get("paper_id") or "latest"))
    out_path = out_dir / (filename or f"{subj}_{pid}.docx")

    d = docx.Document()
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("VISVESVARAYA TECHNOLOGICAL UNIVERSITY / INSTITUTION\n")
    r.bold = True
    r.font.size = Pt(12)
    r2 = p.add_run(f"{paper.get('department') or 'Department of Engineering'}\n{paper.get('exam_type') or 'IAT1'}")
    r2.bold = True
    r2.font.size = Pt(10)

    tbl = d.add_table(rows=1, cols=6)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Q.No", "Part", "Question Description", "Marks", "CO", "RBT"]
    for idx, h in enumerate(headers):
        tbl.rows[0].cells[idx].text = h
        _shade_cell(tbl.rows[0].cells[idx], "E2E8F0")

    for m_idx, mod in enumerate(paper.get("modules") or [], start=1):
        mrow = tbl.add_row()
        mrow.cells[0].merge(mrow.cells[5])
        mrow.cells[0].text = f"MODULE - {m_idx}"
        _shade_cell(mrow.cells[0], "CBD5E1")
        for q_pos, q in enumerate(mod.get("questions") or []):
            if q_pos > 0:
                orow = tbl.add_row()
                orow.cells[0].merge(orow.cells[5])
                orow.cells[0].text = "OR"
            q_num = q.get("question_number") or q.get("mq_index") or ((m_idx - 1) * 2 + q_pos + 1)
            for s_pos, sq in enumerate(_subqs(q)):
                row = tbl.add_row()
                row.cells[0].text = f"Q{q_num}" if s_pos == 0 else ""
                row.cells[1].text = f"({sq.get('letter') or sq.get('label') or 'a'})"
                cell_p = row.cells[2].paragraphs[0]
                add_math_runs_to_docx_paragraph(cell_p, str(sq.get("text") or ""))
                img_path = sq.get("image_path")
                if img_path and Path(img_path).exists():
                    try:
                        run_img = row.cells[2].add_paragraph().add_run()
                        run_img.add_picture(str(img_path), width=Inches(2.4))
                    except Exception:
                        pass
                row.cells[3].text = str(sq.get("marks") or "")
                row.cells[4].text = str(sq.get("co") or f"CO{min(m_idx, 5)}")
                row.cells[5].text = str(sq.get("bloom") or "L2")

    d.save(str(out_path))
    return out_path
