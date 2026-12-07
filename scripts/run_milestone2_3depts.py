from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import fitz

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

TRANSCRIPT_PATH = Path(
    r"C:\Users\Tarun J\.gemini\antigravity\brain\c33159e4-155f-4d02-9105-4ecb9957fb62\.system_generated\logs\transcript.jsonl"
)
SCRATCH_DIR = Path(
    r"C:\Users\Tarun J\.gemini\antigravity\brain\c33159e4-155f-4d02-9105-4ecb9957fb62\scratch"
)
OUT_DIR = APP_ROOT / "workspace" / "milestone2_e2e"

SUBJECTS = [
    {
        "department": "ECE",
        "course_code": "BEC714A",
        "subject": "Satellite Communication",
        "pdf_path": r"c:\Users\Tarun J\OneDrive\Desktop\AION\workspace\uploads\d2cf607e-653\original.pdf",
        "test_regen": True,
    },
    {
        "department": "AI&ML",
        "course_code": "BAD601",
        "subject": "Deep Learning and Reinforcement Learning",
        "pdf_path": r"c:\Users\Tarun J\OneDrive\Desktop\AION\workspace\uploads\1073c946-3c7\original.pdf",
        "test_regen": False,
    },
    {
        "department": "CSE/AI",
        "course_code": "BAD402",
        "subject": "Artificial Intelligence",
        "pdf_path": r"c:\Users\Tarun J\OneDrive\Desktop\AION\workspace\uploads\ca460dca-476\original.pdf",
        "test_regen": False,
    },
]


def _load_api_key() -> None:
    if os.environ.get("AION_API_KEY"):
        return
    if not TRANSCRIPT_PATH.exists():
        raise RuntimeError("AION_API_KEY not set and transcript not found.")
    text = TRANSCRIPT_PATH.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"nvapi-[A-Za-z0-9_-]{20,}", text)
    if not matches:
        raise RuntimeError("No NVIDIA API key found in environment or transcript.")
    os.environ["AION_API_KEY"] = matches[-1]


def _render_pdf_pages(pdf_path: Path, prefix: str, max_pages: int = 2) -> list[str]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    rendered: list[str] = []
    for idx in range(min(max_pages, len(doc))):
        pix = doc[idx].get_pixmap(dpi=150)
        out_png = SCRATCH_DIR / f"{prefix}_p{idx + 1}.png"
        pix.save(str(out_png))
        rendered.append(str(out_png))
    doc.close()
    return rendered


def main() -> int:
    _load_api_key()
    os.environ.setdefault("AION_API_BASE_URL", "https://integrate.api.nvidia.com/v1")
    os.environ.setdefault("AION_LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")

    from backend.app import app

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = app.test_client()
    results = []

    for item in SUBJECTS:
        t0 = time.monotonic()
        code = item["course_code"]
        src_pdf = Path(item["pdf_path"])
        entry: dict = {
            "department": item["department"],
            "course_code": code,
            "subject": item["subject"],
            "source_pdf_exists": src_pdf.exists(),
        }
        if not src_pdf.exists():
            entry["error"] = f"Source PDF missing: {src_pdf}"
            results.append(entry)
            continue

        with src_pdf.open("rb") as fh:
            up_resp = client.post(
                "/api/upload",
                data={"file": (fh, f"{code}.pdf")},
                content_type="multipart/form-data",
            )
        entry["upload_status"] = up_resp.status_code
        if up_resp.status_code not in (200, 201):
            entry["upload_error"] = up_resp.get_json()
            results.append(entry)
            continue
        file_path = up_resp.get_json()["path"]

        gen_resp = client.post(
            "/api/generate",
            json={
                "file_path": file_path,
                "department": item["department"],
                "subject": item["subject"],
                "subject_code": code,
                "course_code": code,
                "exam_type": "IAT1",
                "include_visuals": True,
                "university": "VTU",
            },
        )
        entry["generate_status"] = gen_resp.status_code
        gen_data = gen_resp.get_json() or {}
        if gen_resp.status_code != 200:
            entry["generate_error"] = gen_data
            results.append(entry)
            continue

        paper_id = gen_data["paper_id"]
        paper = gen_data["paper"]
        qa = gen_data.get("qa_report", {})
        entry["paper_id"] = paper_id
        entry["paper_status"] = gen_data.get("paper_status")
        entry["qa_status"] = qa.get("status")
        entry["planned_slots"] = qa.get("planned_slots")
        entry["validated_slots"] = qa.get("validated_slots")
        entry["blocked_reasons"] = qa.get("blocked_reasons", [])

        if item["test_regen"]:
            orig_q1 = paper["modules"][0]["questions"][0]["sub_questions"][0]["text"]
            orig_q2 = paper["modules"][0]["questions"][1]["sub_questions"][0]["text"]
            regen_resp = client.post(
                "/api/regenerate-slot",
                json={"paper_id": paper_id, "question_number": 2, "seed": 777},
            )
            entry["regen_status"] = regen_resp.status_code
            if regen_resp.status_code == 200:
                regen_data = regen_resp.get_json()
                paper = regen_data["paper"]
                new_q1 = paper["modules"][0]["questions"][0]["sub_questions"][0]["text"]
                new_q2 = paper["modules"][0]["questions"][1]["sub_questions"][0]["text"]
                entry["regen_q1_preserved"] = (new_q1 == orig_q1)
                entry["regen_q2_changed"] = (new_q2 != orig_q2)
            else:
                entry["regen_error"] = regen_resp.get_json()

        pdf_resp = client.post("/api/download/pdf", json=paper)
        docx_resp = client.post("/api/export/docx", json=paper)
        entry["pdf_export_status"] = pdf_resp.status_code
        entry["docx_export_status"] = docx_resp.status_code

        if pdf_resp.status_code == 200:
            pdf_out = OUT_DIR / f"{code}.pdf"
            pdf_out.write_bytes(pdf_resp.data)
            entry["pdf_bytes"] = pdf_out.stat().st_size
            entry["rendered_pngs"] = _render_pdf_pages(pdf_out, code, max_pages=2)
        if docx_resp.status_code == 200:
            docx_out = OUT_DIR / f"{code}.docx"
            docx_out.write_bytes(docx_resp.data)
            entry["docx_bytes"] = docx_out.stat().st_size

        entry["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        results.append(entry)
        print(json.dumps(entry, indent=2), flush=True)

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Summary saved to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
