"""Phase 11 Regression Tests for Isolated Run Diagnostics Persistence."""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from backend.agents.contracts import (
    AgentContext,
    GeneratedQuestion,
    OrchestratorResult,
    QAReport,
    QuestionPlan,
    SubPart,
    SubPartPlan,
)
from backend.agents.question_normalizer import QuestionNormalizer
from backend.assessment.registry import resolve_blueprint
from backend.diagnostics.run_diagnostics import (
    append_regeneration_diagnostic,
    compute_questions_digest,
    persist_run_diagnostics,
    redact_secrets,
    to_json_safe,
)
from backend.extraction.artifact import DocumentArtifact, TextBlock


class _DummyEnum(enum.Enum):
    ALPHA = "alpha_val"


@dataclass
class _NestedDC:
    mode: _DummyEnum
    path: Path
    tags: tuple[str, ...]


def _sample_context() -> AgentContext:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    art = DocumentArtifact(
        source_pdf_sha256="abc123",
        source_pdf_path="dummy.pdf",
        page_count=2,
        text_blocks=[TextBlock(id="tb_1", text="Artificial intelligence search algorithms.", page=1, block_role="BODY")],
        figures=[],
    )
    sp = SubPart("a", 6, "Explain BFS search.", "BFS", "BFS uses FIFO queue.", [{"step": "Def", "marks": 6}], "L2", "CO1")
    q = GeneratedQuestion("module_1_Q1", 1, "module_1", 1, 6, "L2", "CO1", "BFS", [sp])
    p = QuestionPlan("module_1_Q1", 1, "module_1", 1, 6, [6], "CO1", "L2", "BFS", [
        SubPartPlan("a", 6, "L2", "CO1", "BFS", ("Artificial intelligence search algorithms.",))
    ])
    return AgentContext(
        request={"subject": "Artificial Intelligence", "course_code": "BAD402", "exam_type": "IAT1"},
        blueprint=cfg,
        artifact=art,
        marks_split=splits,
        plans=[p],
        questions=[q],
        qa_report=QAReport("OK", 1, 1, 1, 1),
    )


# 1. Successful diagnostic serialization
def test_01_successful_diagnostic_serialization(tmp_path: Path) -> None:
    ctx = _sample_context()
    out_path, err = persist_run_diagnostics("paper_test_01", ctx, runs_dir=tmp_path)
    assert err is None
    assert out_path is not None and out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["paper_id"] == "paper_test_01"
    assert data["course"] == "BAD402"
    assert len(data["plans"]) == 1
    assert data["plans"][0]["sub_parts"][0]["evidence_refs"][0]["block_id"] == "tb_1"


# 2. Missing optional AgentContext fields handled gracefully
def test_02_missing_optional_context_fields(tmp_path: Path) -> None:
    cfg, splits = resolve_blueprint("IAT1", "VTU_2022_NEP")
    ctx = AgentContext(request={}, blueprint=cfg, artifact=None, marks_split=splits)
    out_path, err = persist_run_diagnostics("paper_test_02", ctx, runs_dir=tmp_path)
    assert err is None
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["questions_count"] == 0
    assert data["audit_report"] is None
    assert data["refinement_report"] is None


# 3. Serialization of nested dataclasses and enums
def test_03_nested_dataclasses_and_enums() -> None:
    obj = _NestedDC(mode=_DummyEnum.ALPHA, path=Path("a/b/c.pdf"), tags=("x", "y"))
    safe = to_json_safe(obj)
    assert safe == {"mode": "alpha_val", "path": str(Path("a/b/c.pdf")), "tags": ["x", "y"]}


# 4. Diagnostic write failure does not break generation and reports error separately
def test_04_write_failure_does_not_raise_and_reports_error(tmp_path: Path) -> None:
    ctx = _sample_context()
    # Pass a file path as runs_dir to force mkdir/write failure
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    out_path, err = persist_run_diagnostics("paper_test_04", ctx, runs_dir=blocker)
    assert out_path is None
    assert err is not None and err.startswith("DIAGNOSTIC_PERSIST_ERROR:")


# 5. Secret redaction
def test_05_secret_redaction() -> None:
    raw = {
        "api_key": "secret-123",
        "Authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "trace": f"Failed with {'gsk_' + 'dummyTestToken1234567890'} and {'nvapi-' + 'dummyTestToken1234567890'}",
    }
    red = redact_secrets(raw)
    assert red["api_key"] == "[REDACTED]"
    assert red["Authorization"] == "[REDACTED]"
    assert "gsk_" not in red["trace"]
    assert "nvapi-" not in red["trace"]


# 6. Payload size limits
def test_06_payload_size_limits(tmp_path: Path) -> None:
    ctx = _sample_context()
    big_extra = {"blob": "A" * 50000}
    out_path, err = persist_run_diagnostics("paper_test_06", ctx, runs_dir=tmp_path, max_bytes=2048, extra=big_extra)
    assert err is None
    assert out_path is not None and out_path.stat().st_size <= 2048


# 7. Regeneration 422 response capture
def test_07_regeneration_422_response_capture(tmp_path: Path) -> None:
    ctx = _sample_context()
    persist_run_diagnostics("paper_test_07", ctx, runs_dir=tmp_path)
    out_path, err = append_regeneration_diagnostic("paper_test_07", {
        "slot_id": "module_4_Q7",
        "http_status": 422,
        "response_body": {"success": False, "failure_code": "LLM_REPAIR_FAILED"},
        "rejection_stage": "EVALUATION_REFINEMENT_VALIDATION",
        "llm_reached": True,
        "original_question_unchanged": True,
    }, runs_dir=tmp_path)
    assert err is None
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data["regeneration_attempts"]) == 1
    assert data["regeneration_attempts"][0]["http_status"] == 422
    assert data["regeneration_attempts"][0]["rejection_stage"] == "EVALUATION_REFINEMENT_VALIDATION"


# 8. Diagnostic instrumentation does not mutate question content
def test_08_diagnostics_do_not_mutate_questions(tmp_path: Path) -> None:
    ctx = _sample_context()
    h_before = compute_questions_digest(ctx.questions)
    persist_run_diagnostics("paper_test_08", ctx, runs_dir=tmp_path)
    h_after = compute_questions_digest(ctx.questions)
    assert h_before == h_after


# 9. Normalizer remains shadow-only
def test_09_normalizer_remains_shadow_only() -> None:
    norm = QuestionNormalizer()
    assert norm._enable_rewrite is False


# 10. Flask /api/regenerate-slot HTTP 422 captures exact structured response body
def test_10_flask_regenerate_422_captures_exact_response(tmp_path: Path, monkeypatch: Any) -> None:
    import backend.app as app_mod

    ctx = _sample_context()
    pid = "paper_422_probe"
    app_mod._PAPER_STORE[pid] = {
        "request": dict(ctx.request),
        "spec": ctx.blueprint.spec,
        "context": ctx,
    }

    class _FailWriterClient:
        def call(self, prompt: str, **kwargs: Any) -> str:
            return "{}"  # Forces WritingAgent failure -> HTTP 422

    monkeypatch.setattr(app_mod, "_get_api_client", lambda: _FailWriterClient())
    monkeypatch.setattr(
        app_mod,
        "append_regeneration_diagnostic",
        lambda p_id, rec: append_regeneration_diagnostic(p_id, rec, runs_dir=tmp_path),
    )
    try:
        client = app_mod.app.test_client()
        resp = client.post("/api/regenerate-slot", json={"paper_id": pid, "slot_id": "module_1_Q1"})
        assert resp.status_code == 422
        body = resp.get_json()
        assert body["success"] is False
        assert "failure_code" in body

        diag = json.loads((tmp_path / f"{pid}.json").read_text(encoding="utf-8"))
        assert len(diag["regeneration_attempts"]) == 1
        assert diag["regeneration_attempts"][0]["http_status"] == 422
        assert diag["regeneration_attempts"][0]["rejection_stage"] == "WRITING_GENERATION"
        assert diag["regeneration_attempts"][0]["original_question_unchanged"] is True
    finally:
        app_mod._PAPER_STORE.pop(pid, None)


# 11. Normal generated question + multiple subparts persistence
def test_11_persists_bounded_generated_questions_and_subparts(tmp_path: Path) -> None:
    ctx = _sample_context()
    ctx.questions[0].sub_questions.append(
        SubPart("b", 4, "Describe DFS traversal.", "DFS", "DFS uses a stack.", [{"criterion": "Stack", "marks": 4}], "L2", "CO1")
    )
    out_path, err = persist_run_diagnostics("paper_test_11", ctx, runs_dir=tmp_path)
    assert err is None
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["questions_truncated"] is False
    assert len(data["questions"]) == 1
    assert len(data["questions"][0]["sub_questions"]) == 2
    assert data["questions"][0]["sub_questions"][0]["text"] == "Explain BFS search."
    assert data["questions"][0]["sub_questions"][1]["label"] == "b"


# 12. Long generated question text sets explicit truncation flags
def test_12_long_question_text_sets_explicit_truncation_flags(tmp_path: Path) -> None:
    ctx = _sample_context()
    ctx.questions[0].sub_questions[0].text = "X" * 2000
    out_path, err = persist_run_diagnostics("paper_test_12", ctx, runs_dir=tmp_path)
    assert err is None
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["questions_truncated"] is True
    sp0 = data["questions"][0]["sub_questions"][0]
    assert sp0["text_truncated"] is True
    assert sp0["text"].endswith("...[TRUNCATED]")
