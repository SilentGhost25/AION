"""
AION Paper Formatter
Renders generated JSON -> HTML / PDF matching the authoritative VTU QP layout.
"""
from __future__ import annotations
import os
import re
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from jinja2 import Environment, FileSystemLoader
from v0_1.difficulty_policy import format_co_and_rbt
from v0_1.docx_export import _clean_latex_math_for_doc, get_module_for_q

TEMPLATE_DIR = Path(__file__).parent.parent / "templates"
OUTPUT_DIR = Path("generated_papers")
OUTPUT_DIR.mkdir(exist_ok=True)

env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))


def render_paper_html(paper_data: dict) -> str:
    """Render paper data to HTML string."""
    template = env.get_template("vtu_paper.html")
    return template.render(**paper_data)


def _safe_text(val: object) -> str:
    cleaned = _clean_latex_math_for_doc(str(val or ""))
    return _xml_escape(cleaned).replace("\n", "<br/>")


def _get_4part_marks(total_m: int) -> list[int]:
    m = max(1, int(total_m))
    if m == 10:
        return [2, 3, 3, 2]
    if m == 8:
        return [2, 2, 2, 2]
    if m == 6:
        return [1, 2, 2, 1]
    if m == 4:
        return [1, 1, 1, 1]
    if m == 5:
        return [1, 1, 2, 1]
    if m == 7:
        return [2, 2, 2, 1]
    p = m // 4
    rem = m % 4
    res = [p] * 4
    for i in range(rem):
        res[1 + (i % 2)] += 1
    return res


def _build_embedded_table_flowable(table_data, cell_style, hdr_style):
    from reportlab.platypus import Paragraph, Table, TableStyle
    from reportlab.lib import colors

    headers = []
    rows = []
    if isinstance(table_data, dict):
        headers = table_data.get("headers") or []
        rows = table_data.get("rows") or []
    elif isinstance(table_data, list) and table_data:
        if all(isinstance(r, (list, tuple)) for r in table_data):
            headers = list(table_data[0])
            rows = [list(r) for r in table_data[1:]]

    num_cols = max(len(headers), max((len(r) for r in rows), default=0))
    if num_cols == 0:
        return None

    tbl_rows = []
    if headers:
        tbl_rows.append([Paragraph(f"<b>{_safe_text(h)}</b>", hdr_style) for h in headers])
    for r in rows:
        padded = list(r) + [""] * (num_cols - len(r))
        tbl_rows.append([Paragraph(_safe_text(c), cell_style) for c in padded[:num_cols]])

    col_w = 308.0 / num_cols
    t = Table(tbl_rows, colWidths=[col_w] * num_cols)
    style_cmds = [
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if headers:
        style_cmds.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F8")))
    t.setStyle(TableStyle(style_cmds))
    return t


def _append_image_if_valid(desc_cell: list, img_path: str | None, img_cap: str | None, cap_style) -> None:
    if not img_path or not os.path.exists(img_path):
        return
    try:
        from PIL import Image as PILImage
        from reportlab.platypus import Image as RLImage, Paragraph, Spacer

        with PILImage.open(img_path) as pimg:
            pimg.verify()
        with PILImage.open(img_path) as pimg:
            w_px, h_px = pimg.size
        max_w = 210.0
        max_h = 120.0
        scale = min(max_w / max(w_px, 1), max_h / max(h_px, 1))
        draw_w = max(40.0, w_px * scale)
        draw_h = max(30.0, h_px * scale)

        desc_cell.append(Spacer(1, 4))
        desc_cell.append(RLImage(img_path, width=draw_w, height=draw_h))
        if img_cap:
            desc_cell.append(Paragraph(f"<i>Figure: {_safe_text(img_cap)}</i>", cap_style))
    except Exception:
        pass


def _export_pdf_reportlab(paper_data: dict, out_path: Path):
    """Render the full VTU Question Paper & Answer Key PDF matching docx_export.py."""
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        rightMargin=48,
        leftMargin=48,
        topMargin=42,
        bottomMargin=42,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VTUTitle", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, leading=15, alignment=1
    )
    subtitle_style = ParagraphStyle(
        "VTUSubTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, alignment=1
    )
    meta_style = ParagraphStyle(
        "VTUMeta", parent=styles["Normal"], fontName="Helvetica", fontSize=9, leading=11.5
    )
    note_style = ParagraphStyle(
        "VTUNote", parent=styles["Normal"], fontName="Helvetica-BoldOblique", fontSize=9, leading=12
    )
    q_style = ParagraphStyle(
        "VTUQ", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11
    )
    q_center = ParagraphStyle(
        "VTUQCenter", parent=q_style, alignment=1
    )
    bold_style = ParagraphStyle(
        "VTUBold", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11
    )
    bold_center = ParagraphStyle(
        "VTUBoldCenter", parent=bold_style, alignment=1
    )
    cap_style = ParagraphStyle(
        "VTUCap", parent=q_style, fontName="Helvetica-Oblique", fontSize=7.5, leading=9.5
    )
    tbl_hdr_style = ParagraphStyle(
        "VTUTblHdr", parent=bold_center, fontSize=7.5, leading=9.5
    )
    tbl_cell_style = ParagraphStyle(
        "VTUTblCell", parent=q_style, fontSize=7.5, leading=9.5
    )
    section_hdr_style = ParagraphStyle(
        "VTUSecHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13
    )
    mod_ak_style = ParagraphStyle(
        "VTUModAK", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=colors.HexColor("#1E3A8A")
    )

    config = paper_data.get("config") or {}
    subject_name = (
        config.get("subjectName")
        or paper_data.get("subject")
        or paper_data.get("subject_name")
        or "Course Examination"
    )
    subject_code = config.get("subjectCode") or paper_data.get("subject_code") or "VTU2026"
    exam_type = (config.get("examType") or paper_data.get("exam_type") or "IAT1").upper()
    college = paper_data.get("college_name") or "VISVESVARAYA TECHNOLOGICAL UNIVERSITY / INSTITUTION"
    dept = config.get("department") or paper_data.get("department") or "Department of Computer Science & Engineering"
    semester = config.get("semester") or paper_data.get("semester") or "VI Semester"
    max_marks = config.get("maxMarks") or paper_data.get("max_marks") or (100 if "SEE" in exam_type else 50)
    duration = config.get("duration") or paper_data.get("duration") or ("3 Hours" if "SEE" in exam_type else "90 Minutes")

    exam_title_map = {
        "IAT1": "INTERNAL ASSESSMENT TEST - I",
        "IAT2": "INTERNAL ASSESSMENT TEST - II",
        "IAT3": "INTERNAL ASSESSMENT TEST - III",
        "IA": "INTERNAL ASSESSMENT TEST",
        "MID": "MID-TERM EXAMINATION",
        "SEE": "SEMESTER END EXAMINATION",
    }
    exam_full_title = exam_title_map.get(exam_type, f"{exam_type} EXAMINATION")

    story = []
    # --- 1. Institutional Header ---
    story.append(Paragraph(_xml_escape(college), title_style))
    story.append(Spacer(1, 2))
    story.append(Paragraph(f"{_xml_escape(dept)}<br/>{_xml_escape(exam_full_title)}", subtitle_style))
    story.append(Spacer(1, 8))

    # --- 2. Exam Meta Information Grid (3x4, width 516pt) ---
    info_rows = [
        [
            Paragraph("<b>Course Title:</b>", meta_style),
            Paragraph(_xml_escape(str(subject_name)), meta_style),
            Paragraph("<b>Course Code:</b>", meta_style),
            Paragraph(_xml_escape(str(subject_code)), meta_style),
        ],
        [
            Paragraph("<b>Semester:</b>", meta_style),
            Paragraph(_xml_escape(str(semester)), meta_style),
            Paragraph("<b>Max. Marks:</b>", meta_style),
            Paragraph(_xml_escape(str(max_marks)), meta_style),
        ],
        [
            Paragraph("<b>Duration:</b>", meta_style),
            Paragraph(_xml_escape(str(duration)), meta_style),
            Paragraph("<b>Date / Time:</b>", meta_style),
            Paragraph("As Scheduled", meta_style),
        ],
    ]
    meta_table = Table(info_rows, colWidths=[90, 178, 90, 158])
    meta_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#94A3B8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # --- 3. Instructions Line ---
    is_ia = (exam_type in ("IA", "IAT1", "IAT2", "IAT3")) or (int(max_marks) <= 50)
    marks_str = "10 marks (6+4)" if is_ia else "20 marks"
    story.append(Paragraph(
        f"Note: Answer ONE full question from each module. Each full question carries {marks_str}.",
        note_style,
    ))

    paper_status = paper_data.get("status") or paper_data.get("paper_status") or "OK"
    if str(paper_status).upper() == "DEGRADED":
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "[WARNING: DEGRADED MODE — UNRESOLVED SLOTS / QUALITY AUDIT WARNINGS]",
            ParagraphStyle("Deg", parent=bold_center, textColor=colors.HexColor("#B40000")),
        ))
    story.append(Spacer(1, 8))

    # --- 4. Extract Modules / Questions Hierarchy ---
    modules_data = []
    if isinstance(paper_data.get("modules"), list) and paper_data["modules"]:
        modules_data = list(paper_data["modules"])
    elif isinstance(paper_data.get("questions"), list) and paper_data["questions"]:
        by_module = {}
        for q in paper_data["questions"]:
            m_num = get_module_for_q(q)
            by_module.setdefault(m_num, []).append(q)
        for m_num in sorted(by_module.keys()):
            modules_data.append({
                "module_index": m_num,
                "module_title": f"Module {m_num}",
                "questions": by_module[m_num],
            })

    # --- 5. Main 6-Column Question Paper Table (516pt total) ---
    q_rows = [[
        Paragraph("<b>Q.No</b>", bold_center),
        Paragraph("<b>Part</b>", bold_center),
        Paragraph("<b>Question Description</b>", bold_style),
        Paragraph("<b>Marks</b>", bold_center),
        Paragraph("<b>CO</b>", bold_center),
        Paragraph("<b>RBT</b>", bold_center),
    ]]
    table_style_cmds = [
        ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#0F172A")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]

    q_counter = 1
    for mod_idx, mod in enumerate(modules_data, start=1):
        raw_title = mod.get("module_title") or mod.get("title") or ""
        clean_title = re.sub(r"^module[\s_-]*\d+\s*[:\-]\s*", "", raw_title.strip(), flags=re.IGNORECASE).strip()
        m_idx = mod.get("module_index") or mod_idx
        if re.match(r"^module[\s_-]*\d+$", clean_title, re.IGNORECASE) or not clean_title:
            banner_text = f"MODULE - {m_idx}"
        else:
            banner_text = f"MODULE - {m_idx}: {clean_title.upper()}"

        row_idx = len(q_rows)
        q_rows.append([Paragraph(f"<b>{_xml_escape(banner_text)}</b>", bold_center), "", "", "", "", ""])
        table_style_cmds.append(("SPAN", (0, row_idx), (-1, row_idx)))
        table_style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#CBD5E1")))

        questions = mod.get("questions") or []
        for mq_idx, q in enumerate(questions):
            if mq_idx > 0 and mq_idx % 2 == 1:
                or_row_idx = len(q_rows)
                q_rows.append([Paragraph("<b>OR</b>", bold_center), "", "", "", "", ""])
                table_style_cmds.append(("SPAN", (0, or_row_idx), (-1, or_row_idx)))
                table_style_cmds.append(("BACKGROUND", (0, or_row_idx), (-1, or_row_idx), colors.HexColor("#F8FAFC")))

            sub_qs = q.get("sub_questions") or q.get("subQuestions") or q.get("subquestions") or []
            curr_q_no = q.get("question_number") or q.get("questionNumber") or q.get("qNo") or q.get("mq_index") or q_counter

            if not sub_qs:
                txt = q.get("text") or q.get("question_text") or ""
                marks = q.get("marks") or 10
                q_co, q_rbt = format_co_and_rbt(q.get("co") or f"CO{min(mod_idx, 5)}", q.get("bloom") or q.get("bloom_level") or q.get("rbt") or "L2", mod_idx)
                desc_cell = [Paragraph(_safe_text(txt), q_style)]
                tbl_flow = _build_embedded_table_flowable(q.get("table") or q.get("table_data"), tbl_cell_style, tbl_hdr_style)
                if tbl_flow is not None:
                    desc_cell.append(Spacer(1, 4))
                    desc_cell.append(tbl_flow)
                _append_image_if_valid(desc_cell, q.get("image_path") or q.get("figure_path"), q.get("image_caption") or q.get("figure_caption"), cap_style)

                q_rows.append([
                    Paragraph(f"<b>Q{curr_q_no}</b>", bold_center),
                    Paragraph("-", q_center),
                    desc_cell,
                    Paragraph(str(marks), q_center),
                    Paragraph(str(q_co), q_center),
                    Paragraph(str(q_rbt), q_center),
                ])
            else:
                letters = ["a", "b", "c", "d", "e"]
                for s_idx, sq in enumerate(sub_qs):
                    let = sq.get("label") or sq.get("sub_label") or sq.get("letter") or (letters[s_idx] if s_idx < len(letters) else str(s_idx + 1))
                    txt = sq.get("text") or sq.get("question_text") or ""
                    marks = sq.get("marks") or (6 if s_idx == 0 else 4)
                    s_co, s_rbt = format_co_and_rbt(sq.get("co") or f"CO{min(mod_idx, 5)}", sq.get("bloom") or sq.get("bloom_level") or sq.get("rbt") or "L2", mod_idx)

                    if len(sub_qs) > 1:
                        s_img = sq.get("image_path") or sq.get("figure_path")
                        s_cap = sq.get("image_caption") or sq.get("figure_caption")
                    else:
                        s_img = sq.get("image_path") or sq.get("figure_path") or q.get("image_path") or q.get("figure_path")
                        s_cap = sq.get("image_caption") or sq.get("figure_caption") or q.get("image_caption") or q.get("figure_caption")

                    desc_cell = [Paragraph(_safe_text(txt), q_style)]
                    tbl_flow = _build_embedded_table_flowable(sq.get("table") or sq.get("table_data") or q.get("table") or q.get("table_data"), tbl_cell_style, tbl_hdr_style)
                    if tbl_flow is not None:
                        desc_cell.append(Spacer(1, 4))
                        desc_cell.append(tbl_flow)
                    _append_image_if_valid(desc_cell, s_img, s_cap, cap_style)

                    q_rows.append([
                        Paragraph(f"<b>Q{curr_q_no}</b>", bold_center) if s_idx == 0 else Paragraph("", q_center),
                        Paragraph(f"<b>({let})</b>", bold_center),
                        desc_cell,
                        Paragraph(str(marks), q_center),
                        Paragraph(str(s_co), q_center),
                        Paragraph(str(s_rbt), q_center),
                    ])
            q_counter += 1

    main_table = Table(q_rows, colWidths=[40, 34, 328, 38, 38, 38], repeatRows=1)
    main_table.setStyle(TableStyle(table_style_cmds))
    story.append(main_table)

    # --- 6. Course Outcomes Mapping & Coverage Tables ---
    cos = paper_data.get("courseOutcomes") or [
        "Understand fundamental concepts and theoretical foundations",
        "Apply analytical methods and problem-solving techniques",
        "Implement algorithms and system architectures",
        "Analyze performance tradeoffs and design alternatives",
        "Evaluate solution quality and system specifications",
    ]
    story.append(Spacer(1, 10))
    story.append(Paragraph("Course Outcomes (COs) Mapping:", section_hdr_style))
    story.append(Spacer(1, 4))

    co_rows = [[Paragraph("<b>CO Code</b>", bold_center), Paragraph("<b>Course Outcome Description</b>", bold_style)]]
    for i, co_desc in enumerate(cos, start=1):
        co_rows.append([Paragraph(f"<b>CO{i}</b>", bold_center), Paragraph(_safe_text(co_desc), q_style)])
    co_tbl = Table(co_rows, colWidths=[70, 446])
    co_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#94A3B8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(co_tbl)

    # Compute CO & Syllabus coverage identically to docx_export.py
    flat_items = []
    for m_i, m in enumerate(modules_data, start=1):
        mod_num = m.get("module_index") or m_i
        for q in m.get("questions") or []:
            sub_items = q.get("sub_questions") or q.get("subQuestions") or q.get("subquestions")
            if sub_items and isinstance(sub_items, list):
                for sq in sub_items:
                    flat_items.append((mod_num, sq))
            else:
                flat_items.append((mod_num, q))
    total_m_comp = sum(float(it.get("marks") or 0) for _, it in flat_items) or 1.0
    co_totals = {}
    mod_totals = {}
    for mod_num, it in flat_items:
        co_k = str(it.get("co") or it.get("coMapping") or f"CO{min(mod_num, 5)}").strip().upper()
        co_totals[co_k] = co_totals.get(co_k, 0.0) + float(it.get("marks") or 0)
        mod_totals[int(mod_num)] = mod_totals.get(int(mod_num), 0.0) + float(it.get("marks") or 0)

    story.append(Spacer(1, 8))
    story.append(Paragraph("Percentage of CO Coverage:", section_hdr_style))
    story.append(Spacer(1, 3))
    co_cov_tbl = Table(
        [
            [Paragraph("<b>Course Outcomes</b>", bold_style)] + [Paragraph(f"<b>CO{n}</b>", bold_center) for n in range(1, 6)],
            [Paragraph("<b>Percentage</b>", bold_style)] + [Paragraph(f"{round((co_totals.get(f'CO{n}', 0.0) / total_m_comp) * 100)}%", q_center) for n in range(1, 6)],
        ],
        colWidths=[146, 74, 74, 74, 74, 74],
    )
    co_cov_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#94A3B8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(co_cov_tbl)

    story.append(Spacer(1, 8))
    story.append(Paragraph("Percentage of Syllabus Coverage:", section_hdr_style))
    story.append(Spacer(1, 3))
    syl_cov_tbl = Table(
        [
            [Paragraph("<b>Modules Covered</b>", bold_style)] + [Paragraph(f"<b>{n}</b>", bold_center) for n in range(1, 6)],
            [Paragraph("<b>Percentage</b>", bold_style)] + [Paragraph(f"{round((mod_totals.get(n, 0.0) / total_m_comp) * 100)}%", q_center) for n in range(1, 6)],
        ],
        colWidths=[146, 74, 74, 74, 74, 74],
    )
    syl_cov_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#94A3B8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(syl_cov_tbl)

    # --- 7. Examiner Answer Key & 4-Part Scheme of Valuation Appendix ---
    story.append(PageBreak())
    story.append(Paragraph("EXAMINER ANSWER KEY & SCHEME OF VALUATION", title_style))
    story.append(Spacer(1, 2))
    story.append(Paragraph(
        f"<i>Subject: {_xml_escape(str(subject_name))} ({_xml_escape(str(subject_code))}) | {_xml_escape(exam_full_title)} | Maximum Marks: {max_marks}</i>",
        ParagraphStyle("AKSub", parent=q_center, fontSize=9),
    ))
    story.append(Spacer(1, 6))

    framework_box = Table([[Paragraph(
        "<b>Standard VTU 4-Part Valuation Framework:</b><br/>"
        "• Part 1 (Formula / Governing Principles): Formulation, governing laws, and problem definition.<br/>"
        "• Part 2 (Substitution / Diagram): Given parameters with SI units or labeled schematic architecture.<br/>"
        "• Part 3 (Execution / Derivation): Step-by-step intermediate analytical derivation or algorithmic trace.<br/>"
        "• Part 4 (Final Answer / Conclusion): Precise numerical outcome with correct units or summary synthesis.",
        q_style,
    )]], colWidths=[516])
    framework_box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(framework_box)
    story.append(Spacer(1, 8))

    q_counter_ak = 1
    for mod_idx, mod in enumerate(modules_data, start=1):
        story.append(Paragraph(f"MODULE {mod_idx} ANSWER KEY & RUBRIC", mod_ak_style))
        story.append(Spacer(1, 4))

        for q in mod.get("questions") or []:
            sub_qs = q.get("sub_questions") or q.get("subQuestions") or q.get("subquestions") or []
            curr_q_no = q.get("question_number") or q.get("questionNumber") or q.get("qNo") or q.get("mq_index") or q_counter_ak
            items_to_render = []
            if not sub_qs:
                items_to_render.append({
                    "label": "-",
                    "text": q.get("text") or q.get("question_text") or "",
                    "marks": q.get("marks") or 10,
                    "co": q.get("co") or f"CO{min(mod_idx, 5)}",
                    "bloom": q.get("bloom") or q.get("bloom_level") or q.get("rbt") or "L2",
                    "solution": q.get("solution") or q.get("answer") or q.get("model_answer"),
                })
            else:
                letters = ["a", "b", "c", "d", "e"]
                for s_idx, sq in enumerate(sub_qs):
                    s_lbl = sq.get("label") or sq.get("sub_label") or sq.get("letter") or (letters[s_idx] if s_idx < len(letters) else str(s_idx + 1))
                    items_to_render.append({
                        "label": f"({s_lbl})",
                        "text": sq.get("text") or sq.get("question_text") or "",
                        "marks": sq.get("marks") or (6 if s_idx == 0 else 4),
                        "co": sq.get("co") or f"CO{min(mod_idx, 5)}",
                        "bloom": sq.get("bloom") or sq.get("bloom_level") or sq.get("rbt") or "L2",
                        "solution": sq.get("solution") or sq.get("answer") or sq.get("model_answer"),
                    })

            for item in items_to_render:
                m_co, m_rbt = format_co_and_rbt(item["co"], item["bloom"], mod_idx)
                story.append(Paragraph(
                    f"<b>Q{curr_q_no} {_xml_escape(item['label'])} [Marks: {item['marks']} | {m_co} | {m_rbt}]</b>",
                    ParagraphStyle("AKQHead", parent=bold_style, fontSize=9.5, leading=12),
                ))
                story.append(Paragraph(_safe_text(item["text"]), q_style))
                story.append(Spacer(1, 2))
                story.append(Paragraph("<b>Model Solution / Key Milestones:</b>", bold_style))

                sol_text = item["solution"] or (
                    "1. State fundamental definitions, governing laws, and model principles relevant to the question.\n"
                    "2. Formulate labeled schematic / architecture diagram and identify input parameters.\n"
                    "3. Present step-by-step intermediate analytical derivation or state execution.\n"
                    "4. State exact final evaluated result / conclusion and discuss technical implications."
                )
                story.append(Paragraph(
                    _safe_text(sol_text),
                    ParagraphStyle("AKSol", parent=q_style, leftIndent=12),
                ))
                story.append(Spacer(1, 3))

                pm = _get_4part_marks(item["marks"])
                v_tbl = Table(
                    [
                        [Paragraph("<b>Evaluation Component</b>", bold_style), Paragraph("<b>Grading Criteria / Deliverables</b>", bold_style), Paragraph("<b>Marks</b>", bold_center)],
                        [Paragraph("1. Formula / Governing Law", q_style), Paragraph("Correct formulation, governing relations, and initial setup", q_style), Paragraph(f"{pm[0]}M", q_center)],
                        [Paragraph("2. Substitution / Schematic", q_style), Paragraph("Accurate given parameters with SI units or neat labeled diagram", q_style), Paragraph(f"{pm[1]}M", q_center)],
                        [Paragraph("3. Intermediate Execution", q_style), Paragraph("Step-by-step mathematical derivation or procedural workflow", q_style), Paragraph(f"{pm[2]}M", q_center)],
                        [Paragraph("4. Final Answer / Summary", q_style), Paragraph("Exact numerical result with units or critical analytical synthesis", q_style), Paragraph(f"{pm[3]}M", q_center)],
                    ],
                    colWidths=[165, 291, 60],
                )
                v_tbl.setStyle(TableStyle([
                    ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#94A3B8")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ]))
                story.append(v_tbl)
                story.append(Spacer(1, 7))
            q_counter_ak += 1

    doc.build(story)


def export_pdf(paper_data: dict, filename: str = None) -> Path:
    """Export paper to PDF using ReportLab VTU QP formatter (or WeasyPrint if forced)."""
    if not filename:
        subj = paper_data.get("subject") or paper_data.get("subject_name") or "VTU"
        pid = paper_data.get("id") or paper_data.get("paper_id") or "paper"
        filename = f"{subj}_{pid}.pdf"

    out_path = OUTPUT_DIR / filename

    if os.getenv("AION_PDF_USE_WEASYPRINT", "false").lower().strip() in ("1", "true", "yes"):
        try:
            from weasyprint import HTML
            html_content = render_paper_html(paper_data)
            HTML(string=html_content, base_url=str(TEMPLATE_DIR)).write_pdf(str(out_path))
            print(f"[FORMAT] PDF exported via WeasyPrint: {out_path}")
            return out_path
        except (ImportError, OSError, Exception) as weasy_err:
            print(f"[FORMAT] WeasyPrint unavailable ({weasy_err}), falling back to ReportLab: {out_path}")

    _export_pdf_reportlab(paper_data, out_path)
    print(f"[FORMAT] PDF exported in VTU QP format: {out_path}")
    return out_path


def get_preview_html(paper_data: dict) -> str:
    """Return HTML for frontend live preview."""
    return render_paper_html(paper_data)
