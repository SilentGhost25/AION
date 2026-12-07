"""Generate a complete VTU question paper using a multi-provider / multi-key API pool."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

load_dotenv(APP_ROOT / ".env", override=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a VTU question paper using pooled API keys.")
    parser.add_argument("--pdf", required=True, help="Path to syllabus/notes PDF")
    parser.add_argument("--subject", required=True, help="Course / Subject title")
    parser.add_argument("--code", required=True, help="Course code (e.g. BAD402, BEC714A)")
    parser.add_argument("--department", default="Department of Engineering", help="Department name")
    parser.add_argument("--exam-type", default="IAT1", choices=["IAT1", "IAT2", "SEE"], help="Exam type")
    parser.add_argument("--scheme", default="VTU_2022_NEP", help="Blueprint scheme ID")
    parser.add_argument("--pool-config", default=None, help="Optional JSON file listing API keys & providers")
    parser.add_argument("--no-visuals", action="store_true", help="Disable diagram attachment")
    parser.add_argument("--out-dir", default=str(APP_ROOT / "workspace" / "generated_papers"), help="Export directory")
    args = parser.parse_args()

    from backend.agents.contracts import AgentContext
    from backend.agents.orchestrator import AgentOrchestrator
    from backend.assessment.registry import resolve_blueprint
    from backend.export.export_gate import canonicalize_paper_payload
    from backend.export.vtu_exporter import export_docx, export_pdf
    from backend.extraction.extractor import extract_document
    from backend.llm.key_pool import PooledAPIClient, load_pool_from_env

    default_cfg = APP_ROOT / "pool_config.json"
    cfg_path = Path(args.pool_config) if args.pool_config else (default_cfg if default_cfg.exists() else None)
    endpoints = load_pool_from_env(cfg_path)
    if not endpoints:
        print(
            "ERROR: No API keys found. Set AION_API_KEYS / GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY "
            "or pass --pool-config pool_config.json",
            file=sys.stderr,
        )
        return 2

    print(f"Loaded {len(endpoints)} API endpoint(s): {[f'{e.name}({e.provider})' for e in endpoints]}", flush=True)

    artifact = extract_document(Path(args.pdf), cache_root=APP_ROOT / "workspace" / "derived")
    cfg, splits = resolve_blueprint(args.exam_type, args.scheme)
    client = PooledAPIClient(endpoints)

    t0 = time.monotonic()
    req_body = {
        "department": args.department,
        "subject": args.subject,
        "subject_code": args.code,
        "exam_type": args.exam_type,
        "include_visuals": not args.no_visuals,
    }
    ctx = AgentContext(request=req_body, blueprint=cfg, artifact=artifact, marks_split=splits)
    res = AgentOrchestrator(api_client=client).run(ctx)
    elapsed = round(time.monotonic() - t0, 2)

    qa = res.qa_report
    summary = {
        "course_code": args.code,
        "subject": args.subject,
        "department": args.department,
        "duration_seconds": elapsed,
        "qa_status": qa.status if qa else "UNKNOWN",
        "planned_slots": qa.planned_slots if qa else 0,
        "validated_slots": qa.validated_slots if qa else 0,
        "blocked_reasons": qa.blocked_reasons if qa else [],
        "writing_failures": [{"slot_id": f.slot_id, "code": f.failure_code, "detail": f.failure_detail} for f in ctx.writing_failures],
        "api_stats": dict(client.stats),
        "pool_breakdown": client.pool_summary(),
        "pdf_path": None,
        "docx_path": None,
    }

    if qa and qa.status in ("OK", "DEGRADED"):
        by_mod: dict[int, list] = {m: [] for m in range(1, cfg.spec.module_count + 1)}
        for q in res.questions:
            by_mod.setdefault(q.module_idx, []).append(q.to_dict())
        paper = {
            "paper_id": f"pool_{args.code}",
            "status": res.paper_status,
            "department": args.department,
            "subject": args.subject,
            "subject_name": args.subject,
            "subject_code": args.code,
            "semester": "VI Semester",
            "exam_type": cfg.spec.exam_type,
            "max_marks": cfg.spec.max_marks,
            "duration": cfg.spec.duration,
            "modules": [{"module_index": m, "module_title": f"Module {m}", "questions": qs} for m, qs in sorted(by_mod.items())],
        }
        canonicalize_paper_payload(paper)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_p = export_pdf(paper, out_dir=out_dir, filename=f"Pooled_{args.code}.pdf")
        docx_p = export_docx(paper, out_dir=out_dir, filename=f"Pooled_{args.code}.docx")
        summary["pdf_path"] = str(pdf_p)
        summary["pdf_bytes"] = pdf_p.stat().st_size
        summary["docx_path"] = str(docx_p)
        summary["docx_bytes"] = docx_p.stat().st_size

    print(json.dumps(summary, indent=2), flush=True)
    return 0 if (qa and qa.status in ("OK", "DEGRADED")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
