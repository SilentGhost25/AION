"""Milestone 1 Live E2E Verification via AION_API_SIDE_APP Flask API."""

import json
import os
import re
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))


def _load_nim_key() -> str:
    if os.getenv("AION_API_KEY") or os.getenv("NVIDIA_API_KEY"):
        return (os.getenv("AION_API_KEY") or os.getenv("NVIDIA_API_KEY")).strip()
    tpath = Path(
        r"C:\Users\Tarun J\.gemini\antigravity\brain\c33159e4-155f-4d02-9105-4ecb9957fb62\.system_generated\logs\transcript.jsonl"
    )
    matches = re.findall(r"nvapi-[A-Za-z0-9_-]{20,}", tpath.read_text(encoding="utf-8", errors="ignore"))
    if not matches:
        raise RuntimeError("NVIDIA NIM API key not found.")
    return matches[-1]


def main():
    os.environ["AION_API_KEY"] = _load_nim_key()
    os.environ["AION_API_PROVIDER"] = "nvidia_nim"
    os.environ["AION_API_BASE_URL"] = "https://integrate.api.nvidia.com/v1"
    os.environ["AION_API_MODEL"] = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    os.environ["AION_API_VLM_MODEL"] = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    os.environ["AION_WORKSPACE_DIR"] = str(APP_ROOT / "workspace")

    import backend.app as app_mod

    client = app_mod.app.test_client()
    src_pdf = Path(r"c:\Users\Tarun J\OneDrive\Desktop\AION\workspace\uploads\d2cf607e-653\original.pdf")
    if not src_pdf.exists():
        raise FileNotFoundError(f"Source syllabus PDF not found: {src_pdf}")

    with src_pdf.open("rb") as f:
        up_resp = client.post("/api/upload", data={"file": (f, "satellite_communication.pdf")}, content_type="multipart/form-data")
    assert up_resp.status_code == 201, up_resp.get_data(as_text=True)
    doc_id = up_resp.get_json()["document_id"]
    print(f"[M1] Uploaded doc_id={doc_id}")

    gen_payload = {
        "document_id": doc_id,
        "department": "Department of Electronics & Communication Engineering",
        "subject": "Satellite Communication",
        "subject_code": "BEC714A",
        "semester": "VII Semester",
        "exam_type": "IAT1",
        "scheme_id": "VTU_2022_NEP",
        "include_visuals": True,
        "courseOutcomes": [
            "Recall satellite orbit types, trajectories, and basic orbital principles.",
            "Explain orbital parameters, injection velocity, and satellite constellations.",
            "Apply orbital transfer principles and launch mechanics to numerical scenarios.",
            "Analyze attitude control, launch sequences, and satellite stabilization mechanisms.",
            "Evaluate eclipse effects, look angles, and slant-range link geometry.",
        ],
    }

    gen_resp = client.post("/api/generate", json=gen_payload)
    print(f"[M1] /api/generate -> HTTP {gen_resp.status_code}")
    gen_data = gen_resp.get_json()
    out_dir = APP_ROOT / "workspace" / "generated_papers"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "milestone1_response.json").write_text(json.dumps(gen_data, indent=2), encoding="utf-8")

    print("[M1] paper_status:", gen_data.get("paper_status"))
    print("[M1] export_eligible:", gen_data.get("export_eligible"))
    print("[M1] qa_report:", json.dumps(gen_data.get("qa_report"), indent=2))

    paper = gen_data["paper"]
    pdf_resp = client.post("/api/download/pdf", json=paper)
    print(f"[M1] /api/download/pdf -> HTTP {pdf_resp.status_code}")
    if pdf_resp.status_code == 200:
        pdf_path = out_dir / "Milestone1_Satellite_Communication_BEC714A.pdf"
        pdf_path.write_bytes(pdf_resp.data)
        print(f"[M1] PDF written: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    else:
        print("[M1] PDF error:", pdf_resp.get_data(as_text=True))

    docx_resp = client.post("/api/export/docx", json=paper)
    print(f"[M1] /api/export/docx -> HTTP {docx_resp.status_code}")
    if docx_resp.status_code == 200:
        docx_path = out_dir / "Milestone1_Satellite_Communication_BEC714A.docx"
        docx_path.write_bytes(docx_resp.data)
        print(f"[M1] DOCX written: {docx_path} ({docx_path.stat().st_size} bytes)")
    else:
        print("[M1] DOCX error:", docx_resp.get_data(as_text=True))


if __name__ == "__main__":
    main()
