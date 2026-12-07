"""AION API Edition — Clean Flask Backend API."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file, send_from_directory

from backend.agents.checking_agent import CheckingAgent
from backend.agents.contracts import AgentContext, GeneratedQuestion, OrchestratorResult
from backend.agents.evaluation_agent import EvaluationAgent
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.refinement_agent import RefinementAgent
from backend.agents.writing_agent import WritingAgent
from backend.assessment.registry import resolve_blueprint
from backend.diagnostics.run_diagnostics import (
    append_regeneration_diagnostic,
    compute_questions_digest,
    persist_run_diagnostics,
)
from backend.extraction.extractor import extract_document
from backend.llm.api_client import APIClient
from backend.llm.key_pool import PooledAPIClient, load_pool_from_env

_DEFAULT_API_CLIENT = APIClient
_SHARED_POOL_CLIENT: PooledAPIClient | None = None


def _get_api_client():
    global _SHARED_POOL_CLIENT
    if APIClient is not _DEFAULT_API_CLIENT:
        return APIClient()
    pool_file = _APP_ROOT / "pool_config.json"
    if _SHARED_POOL_CLIENT is not None:
        return _SHARED_POOL_CLIENT
    eps = load_pool_from_env(pool_file if pool_file.exists() else None)
    if len(eps) > 1 or pool_file.exists():
        _SHARED_POOL_CLIENT = PooledAPIClient(eps)
        return _SHARED_POOL_CLIENT
    return APIClient()
from backend.export.export_gate import ExportGate, canonicalize_paper_payload
from backend.export.vtu_exporter import export_docx, export_pdf

load_dotenv(override=False)

app = Flask(__name__)

_APP_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE = Path(os.getenv("AION_WORKSPACE_DIR", str(_APP_ROOT / "workspace"))).resolve()
_UPLOADS = _WORKSPACE / "uploads"
_CACHE = _WORKSPACE / "derived"
_EXPORTS = _WORKSPACE / "generated_papers"
_EXPORT_REGISTRY: Dict[str, Dict[str, Any]] = {}
_PAPER_STORE: Dict[str, Dict[str, Any]] = {}


def _build_paper_dict(
    paper_id: str,
    req_body: Dict[str, Any],
    spec,
    orch_res,
) -> Dict[str, Any]:
    by_mod: Dict[int, list] = {m: [] for m in range(1, spec.module_count + 1)}
    for q in orch_res.questions:
        by_mod.setdefault(q.module_idx, []).append(q.to_dict())

    modules = [
        {"module_index": m_idx, "module_title": f"Module {m_idx}", "questions": qs}
        for m_idx, qs in sorted(by_mod.items())
    ]
    return {
        "paper_id": paper_id,
        "status": orch_res.paper_status,
        "department": req_body.get("department") or "Department of Engineering",
        "subject": req_body.get("subject") or "Engineering Subject",
        "subject_name": req_body.get("subject") or "Engineering Subject",
        "subject_code": (
            req_body.get("subject_code")
            or req_body.get("course_code")
            or req_body.get("courseCode")
            or "VTU-CODE"
        ),
        "semester": req_body.get("semester") or "VI Semester",
        "exam_type": spec.exam_type,
        "max_marks": spec.max_marks,
        "duration": spec.duration,
        "courseOutcomes": req_body.get("courseOutcomes") or [
            f"Course Outcome {i}" for i in range(1, spec.co_count + 1)
        ],
        "modules": modules,
    }


@app.route("/api/health", methods=["GET"])
def health():
    client = _get_api_client()
    if isinstance(client, PooledAPIClient):
        return jsonify({
            "status": "ok",
            "mode": "api_pool",
            "pool_size": len(client.pool_summary()),
            "providers": [p["name"] for p in client.pool_summary()],
            "has_api_key": True,
        })
    return jsonify({
        "status": "ok",
        "mode": "api_only",
        "provider": client.config.provider,
        "model": client.config.model,
        "has_api_key": bool(client.config.api_key),
    })


@app.route("/api/upload", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "Missing file field"}), 400
    f = request.files["file"]
    doc_id = str(uuid.uuid4())[:12]
    doc_dir = _UPLOADS / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(f.filename or "document.pdf").suffix or ".pdf"
    dest = doc_dir / f"original{ext}"
    f.save(str(dest))
    return jsonify({"document_id": doc_id, "id": doc_id, "filename": f.filename, "path": str(dest)}), 201


@app.route("/api/generate", methods=["POST"])
def generate_paper():
    body = request.get_json(silent=True) or {}
    doc_path_str = body.get("file_path")
    doc_id = body.get("document_id") or body.get("file_id")
    if not doc_path_str and doc_id:
        matches = list((_UPLOADS / str(doc_id)).glob("original.*"))
        if matches:
            doc_path_str = str(matches[0])
    if not doc_path_str or not Path(doc_path_str).exists():
        return jsonify({"error": "Document not found. Upload via /api/upload or pass valid file_path."}), 400

    cfg, splits = resolve_blueprint(
        exam_type=body.get("exam_type", "IAT1"),
        scheme_id=body.get("scheme_id", "VTU_2022_NEP"),
        marks_split=body.get("marks_split"),
    )
    artifact = extract_document(Path(doc_path_str), cache_root=_CACHE)
    ctx = AgentContext(request=body, blueprint=cfg, artifact=artifact, marks_split=splits)
    orch = AgentOrchestrator(api_client=_get_api_client(), max_write_attempts=int(body.get("max_write_attempts", 3)))
    res = orch.run(ctx)

    paper_id = f"paper_{uuid.uuid4().hex[:12]}"
    paper = _build_paper_dict(paper_id, body, cfg.spec, res)
    digest = canonicalize_paper_payload(paper)
    eligible = res.paper_status in ("OK", "DEGRADED")
    _EXPORT_REGISTRY[paper_id] = {
        "digest": digest,
        "export_eligible": eligible,
        "blocked_reasons": res.qa_report.blocked_reasons if res.qa_report else [],
    }
    _PAPER_STORE[paper_id] = {
        "request": dict(body),
        "spec": cfg.spec,
        "context": ctx,
    }
    _, diag_err = persist_run_diagnostics(
        paper_id=paper_id,
        context=ctx,
        result=res,
        export_decision={
            "export_eligible": eligible,
            "blocked_reasons": res.qa_report.blocked_reasons if res.qa_report else [],
        },
    )

    resp_body = {
        "success": res.success,
        "paper_id": paper_id,
        "paper_status": res.paper_status,
        "export_eligible": eligible,
        "paper": paper,
        "qa_report": vars(res.qa_report) if res.qa_report else {},
        "telemetry": res.telemetry,
    }
    if diag_err:
        resp_body["diagnostic_error"] = diag_err
    return jsonify(resp_body), 200


def _authorize_export(body: Dict[str, Any]):
    pid = body.get("paper_id")
    if pid and pid in _EXPORT_REGISTRY:
        rec = _EXPORT_REGISTRY[pid]
        if not rec["export_eligible"]:
            return jsonify({"code": "EXPORT_INELIGIBLE", "error": "Paper is blocked", "blocked_reasons": rec["blocked_reasons"]}), 403
        if canonicalize_paper_payload(body) != rec["digest"]:
            return jsonify({"code": "PAYLOAD_DIGEST_MISMATCH", "error": "Payload altered since generation"}), 409
    gate = ExportGate.evaluate_dict(body)
    if not gate.passed:
        return jsonify({"code": "PHYSICAL_VALIDATION_FAILED", "error": gate.message, "failures": gate.failures}), 422
    return None


@app.route("/api/regenerate-slot", methods=["POST"])
def regenerate_slot():
    body = request.get_json(silent=True) or {}
    paper_id = str(body.get("paper_id") or "").strip()
    if not paper_id or paper_id not in _PAPER_STORE:
        err_body = {"error": f"Unknown paper_id: {paper_id!r}"}
        if paper_id:
            append_regeneration_diagnostic(paper_id, {
                "request_payload": body,
                "http_status": 404,
                "response_body": err_body,
                "rejection_stage": "PAPER_LOOKUP",
                "llm_reached": False,
                "original_question_unchanged": True,
            })
        return jsonify(err_body), 404

    stored = _PAPER_STORE[paper_id]
    ctx: AgentContext = stored["context"]
    spec = stored["spec"]
    orig_req = stored["request"]
    before_digest = compute_questions_digest(ctx.questions)

    target_slot_id = body.get("slot_id")
    target_q_no = body.get("question_number") or body.get("qNo")
    plan = None
    for p in ctx.plans:
        if target_slot_id and p.slot_id == target_slot_id:
            plan = p
            break
        if target_q_no is not None and p.global_q_idx == int(target_q_no):
            plan = p
            break
    if plan is None:
        err_body = {"error": "Target slot not found in paper plan"}
        append_regeneration_diagnostic(paper_id, {
            "request_payload": body,
            "http_status": 404,
            "response_body": err_body,
            "rejection_stage": "SLOT_LOOKUP",
            "llm_reached": False,
            "original_question_unchanged": compute_questions_digest(ctx.questions) == before_digest,
        })
        return jsonify(err_body), 404

    if getattr(plan, "planning_insufficient", False):
        err_body = {
            "success": False,
            "error": f"Slot {plan.slot_id} cannot be regenerated: {plan.planning_failure_detail or 'INSUFFICIENT_L3_EVIDENCE'}",
            "failure_code": "INSUFFICIENT_L3_EVIDENCE",
        }
        append_regeneration_diagnostic(paper_id, {
            "request_payload": body,
            "slot_id": plan.slot_id,
            "http_status": 422,
            "response_body": err_body,
            "rejection_stage": "PLANNING_EVIDENCE_INSUFFICIENCY",
            "llm_reached": False,
            "original_question_unchanged": compute_questions_digest(ctx.questions) == before_digest,
        })
        return jsonify(err_body), 422

    other_questions = [q for q in ctx.questions if q.slot_id != plan.slot_id]
    old_texts = [sp.text for q in ctx.questions if q.slot_id == plan.slot_id for sp in q.sub_questions]
    avoid_texts = [sp.text for q in other_questions for sp in q.sub_questions] + old_texts
    subject = str(orig_req.get("subject") or "Engineering Subject")

    client = _get_api_client()
    writer = WritingAgent(
        api_client=client,
        max_attempts=3,
        seed=int(body.get("seed", 101)),
        initial_temperature=0.35,
    )
    new_sps = []
    for sp_plan in plan.sub_part_plans:
        sp, err_code, err_detail = writer._generate_subpart(
            sp_plan,
            subject=subject,
            sibling_texts=[s.text for s in new_sps],
            paper_texts=avoid_texts,
        )
        if sp is None:
            err_body = {
                "success": False,
                "error": f"Regeneration failed; original question preserved ({err_code}: {err_detail})",
                "failure_code": err_code,
            }
            append_regeneration_diagnostic(paper_id, {
                "request_payload": body,
                "slot_id": plan.slot_id,
                "http_status": 422,
                "response_body": err_body,
                "rejection_stage": "WRITING_GENERATION",
                "llm_reached": True,
                "original_question_unchanged": compute_questions_digest(ctx.questions) == before_digest,
            })
            return jsonify(err_body), 422
        new_sps.append(sp)

    vis_sps = [sp for sp in new_sps if sp.image_path]
    cand_q = GeneratedQuestion(
        slot_id=plan.slot_id,
        module_idx=plan.module_idx,
        module_id=plan.module_id,
        global_q_idx=plan.global_q_idx,
        marks=plan.total_marks,
        bloom=plan.bloom,
        co=plan.co,
        topic=plan.topic,
        sub_questions=new_sps,
        references_image=bool(vis_sps),
        image_path=vis_sps[0].image_path if vis_sps else None,
        figure_id=vis_sps[0].figure_id if vis_sps else None,
        figure_caption=vis_sps[0].figure_caption if vis_sps else None,
        image_sha256=vis_sps[0].image_sha256 if vis_sps else None,
    )

    slot_ctx = AgentContext(
        request=orig_req,
        blueprint=ctx.blueprint,
        artifact=ctx.artifact,
        marks_split=ctx.marks_split,
        plans=[plan],
        questions=[cand_q],
    )
    eval_res = EvaluationAgent(api_client=client).run(slot_ctx)
    slot_ctx.audit_report = eval_res.payload
    ref_res = RefinementAgent(api_client=client).run(slot_ctx)
    final_cand = ref_res.payload.repaired_questions[0]
    if final_cand.is_unresolved:
        err_body = {
            "success": False,
            "error": f"Replacement failed validation; original preserved ({final_cand.failure_code}: {final_cand.failure_detail})",
            "failure_code": final_cand.failure_code,
        }
        append_regeneration_diagnostic(paper_id, {
            "request_payload": body,
            "slot_id": plan.slot_id,
            "http_status": 422,
            "response_body": err_body,
            "rejection_stage": "EVALUATION_REFINEMENT_VALIDATION",
            "audit_verdicts": slot_ctx.audit_report.verdicts if slot_ctx.audit_report else [],
            "refinement_outcomes": ref_res.payload.outcomes if ref_res.payload else [],
            "llm_reached": True,
            "original_question_unchanged": compute_questions_digest(ctx.questions) == before_digest,
        })
        return jsonify(err_body), 422

    # Validate full paper with candidate swapped in before committing to _PAPER_STORE
    cand_questions = sorted(other_questions + [final_cand], key=lambda q: q.global_q_idx)
    check_ctx = AgentContext(
        request=orig_req,
        blueprint=ctx.blueprint,
        artifact=ctx.artifact,
        marks_split=ctx.marks_split,
        plans=ctx.plans,
        questions=cand_questions,
        writing_failures=[f for f in ctx.writing_failures if f.slot_id != plan.slot_id],
        audit_report=slot_ctx.audit_report,
    )
    chk_res = CheckingAgent().run(check_ctx)
    qa = chk_res.payload
    if qa.status == "BLOCKED":
        err_body = {
            "success": False,
            "error": f"Replacement blocked by CheckingAgent; original preserved ({qa.blocked_reasons})",
            "blocked_reasons": qa.blocked_reasons,
        }
        append_regeneration_diagnostic(paper_id, {
            "request_payload": body,
            "slot_id": plan.slot_id,
            "http_status": 422,
            "response_body": err_body,
            "rejection_stage": "CHECKING_AGENT_POST_VALIDATION",
            "llm_reached": True,
            "original_question_unchanged": compute_questions_digest(ctx.questions) == before_digest,
        })
        return jsonify(err_body), 422

    ctx.questions = cand_questions
    ctx.writing_failures = check_ctx.writing_failures
    ctx.qa_report = qa
    orch_res = OrchestratorResult(True, qa.status, ctx.questions, qa, ctx.telemetry)
    paper = _build_paper_dict(paper_id, orig_req, spec, orch_res)
    _EXPORT_REGISTRY[paper_id] = {
        "digest": canonicalize_paper_payload(paper),
        "export_eligible": True,
        "blocked_reasons": [],
    }
    _PAPER_STORE[paper_id]["context"] = ctx
    append_regeneration_diagnostic(paper_id, {
        "request_payload": body,
        "slot_id": plan.slot_id,
        "http_status": 200,
        "response_body": {"success": True, "paper_status": qa.status, "qa_report": vars(qa)},
        "rejection_stage": None,
        "llm_reached": True,
        "original_question_unchanged": False,
        "regenerated_questions_sha256": compute_questions_digest(ctx.questions),
    })
    return jsonify({
        "success": True,
        "paper_id": paper_id,
        "paper_status": qa.status,
        "export_eligible": True,
        "paper": paper,
        "qa_report": vars(qa),
    }), 200


_ALLOWED_FIGURE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


@app.route("/api/figures/<doc_hash>/<filename>", methods=["GET"])
def serve_figure(doc_hash: str, filename: str):
    if not re.fullmatch(r"[a-fA-F0-9]{8,64}", doc_hash or ""):
        return jsonify({"error": "Invalid document hash"}), 400
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return jsonify({"error": "Invalid filename"}), 400
    if Path(filename).name != filename or Path(filename).suffix.lower() not in _ALLOWED_FIGURE_EXTS:
        return jsonify({"error": "Unsupported figure file"}), 400

    fig_dir = (_CACHE / doc_hash / "figures").resolve()
    if not fig_dir.is_dir():
        return jsonify({"error": "Document figures not found"}), 404
    target = (fig_dir / filename).resolve()
    if not target.is_relative_to(fig_dir) or not target.is_file():
        return jsonify({"error": "Figure not found"}), 404
    return send_file(str(target))


@app.route("/api/download/pdf", methods=["POST"])
def download_pdf():
    body = request.get_json(silent=True) or {}
    err = _authorize_export(body)
    if err is not None:
        return err
    out_path = export_pdf(body, out_dir=_EXPORTS)
    return send_file(str(out_path), mimetype="application/pdf", as_attachment=True)


@app.route("/api/export/docx", methods=["POST"])
def download_docx():
    body = request.get_json(silent=True) or {}
    err = _authorize_export(body)
    if err is not None:
        return err
    out_path = export_docx(body, out_dir=_EXPORTS)
    return send_file(str(out_path), mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document", as_attachment=True)


_FRONTEND_DIST = _APP_ROOT / "frontend" / "dist"


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if path.startswith("api/"):
        return jsonify({"error": "Not found"}), 404
    if _FRONTEND_DIST.exists():
        candidate = _FRONTEND_DIST / path
        if path and candidate.is_file():
            return send_from_directory(str(_FRONTEND_DIST), path)
        index_html = _FRONTEND_DIST / "index.html"
        if index_html.exists():
            return send_from_directory(str(_FRONTEND_DIST), "index.html")
    return jsonify({
        "service": "AION API Edition",
        "status": "running",
        "hint": "Build frontend (`cd frontend && pnpm run build`) or run Vite dev server on :5174.",
    }), 200


if __name__ == "__main__":
    app.run(
        host=os.getenv("AION_HOST", "0.0.0.0"),
        port=int(os.getenv("AION_PORT", "8100")),
        debug=False,
    )
