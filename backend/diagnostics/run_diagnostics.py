"""Isolated, non-mutating run diagnostics persistence for AION_API_SIDE_APP.

Writes bounded, secret-redacted JSON traces to `workspace/runs/<paper_id>.json`
using atomic file replacement. Never mutates AgentContext or GeneratedQuestion,
and never breaks paper generation on serialization or I/O errors.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import dataclasses
import enum
import hashlib
import json
import logging
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

_LOG = logging.getLogger(__name__)

DEFAULT_MAX_BYTES = 512 * 1024  # 512 KiB per run file
DEFAULT_MAX_STR_LEN = 1200

_SENSITIVE_KEY_RE = re.compile(
    r"(?:api[_-]?key|authorization|auth[_-]?token|secret|password|bearer|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"\b(?:gsk_[A-Za-z0-9]{10,}|nvapi-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9_\-]{10,}|Bearer\s+[A-Za-z0-9._\-]{8,})\b"
)


def redact_secrets(value: Any, max_str_len: int = DEFAULT_MAX_STR_LEN) -> Any:
    """Recursively redact secrets/API keys and bound string lengths."""
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if _SENSITIVE_KEY_RE.search(ks):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = redact_secrets(v, max_str_len=max_str_len)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, str):
        redacted = _SECRET_VALUE_RE.sub("[REDACTED]", value)
        if len(redacted) > max_str_len:
            return redacted[:max_str_len] + "...[TRUNCATED]"
        return redacted
    return value


def to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Convert dataclasses, Enums, Paths, sets, and tuples to JSON-safe primitives."""
    if _depth > 12:
        return "[MAX_DEPTH]"
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_json_safe(getattr(obj, f.name), _depth + 1) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_json_safe(v, _depth + 1) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return to_json_safe(obj.to_dict(), _depth + 1)
    if hasattr(obj, "__dict__"):
        return to_json_safe(vars(obj), _depth + 1)
    return str(obj)


def compute_questions_digest(questions: Any) -> str:
    """Deterministic SHA-256 of GeneratedQuestion list without mutating inputs."""
    if not questions:
        return hashlib.sha256(b"[]").hexdigest()
    safe = to_json_safe(questions)
    encoded = json.dumps(safe, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_critical_llm_event(ev: Any) -> bool:
    if not isinstance(ev, dict):
        return False
    outcome = str(ev.get("outcome") or "").lower()
    http_status = ev.get("http_status")
    return bool(
        outcome != "success"
        or ev.get("fallback_from_endpoint")
        or (isinstance(http_status, int) and http_status >= 400)
        or (isinstance(ev.get("attempt_number"), int) and ev.get("attempt_number", 1) > 1)
    )


def _is_critical_candidate(cand: Any) -> bool:
    if not isinstance(cand, dict):
        return False
    status = str(cand.get("status") or "").lower()
    return bool(status in ("rejected", "failed", "error") or cand.get("rejection_reason") or cand.get("error"))


def _trim_telemetry_section(
    telemetry: Dict[str, Any],
    keep_noncritical_llm: int = 20,
    keep_accepted_candidates: int = 10,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Deterministically trim telemetry while retaining critical failure/provider/rejection events."""
    trimmed_tel = dict(telemetry)
    dropped = {"llm_call_events_dropped": 0, "candidate_history_dropped": 0}

    events = telemetry.get("llm_call_events")
    if isinstance(events, list):
        critical = [e for e in events if _is_critical_llm_event(e)]
        non_critical = [e for e in events if not _is_critical_llm_event(e)]
        kept_non_critical = non_critical[-keep_noncritical_llm:] if keep_noncritical_llm > 0 else []
        dropped["llm_call_events_dropped"] = max(0, len(non_critical) - len(kept_non_critical))
        trimmed_tel["llm_call_events"] = critical + kept_non_critical

    cands = telemetry.get("candidate_history")
    if isinstance(cands, list):
        critical_c = [c for c in cands if _is_critical_candidate(c)]
        non_critical_c = [c for c in cands if not _is_critical_candidate(c)]
        kept_non_critical_c = non_critical_c[-keep_accepted_candidates:] if keep_accepted_candidates > 0 else []
        dropped["candidate_history_dropped"] = max(0, len(non_critical_c) - len(kept_non_critical_c))
        trimmed_tel["candidate_history"] = critical_c + kept_non_critical_c

    return trimmed_tel, dropped


def _atomic_write_json(target: Path, payload: Dict[str, Any], max_bytes: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    encoded = raw.encode("utf-8")
    if len(encoded) > max_bytes:
        # Tier 1: Trim large optional sections gracefully while keeping core summaries & telemetry
        trimmed = dict(payload)
        truncation_indicators: Dict[str, bool] = {
            "payload_truncated": True,
            "plans_trimmed": False,
            "normalization_trimmed": False,
            "questions_solution_trimmed": bool(trimmed.get("questions_truncated")),
            "telemetry_trimmed": False,
            "minimal_fallback_applied": False,
        }
        orig_plans = trimmed.get("plans", [])
        if isinstance(orig_plans, list) and len(orig_plans) > 10:
            truncation_indicators["plans_trimmed"] = True
        trimmed["plans"] = orig_plans[:10] if isinstance(orig_plans, list) else []
        for p in trimmed["plans"]:
            if isinstance(p, dict):
                for sp in p.get("sub_part_plans") or []:
                    if isinstance(sp, dict) and isinstance(sp.get("evidence_texts"), list):
                        sp["evidence_texts"] = [str(e)[:120] for e in sp["evidence_texts"][:2]]
                        truncation_indicators["plans_trimmed"] = True
        if isinstance(trimmed.get("normalization_report"), dict):
            if "normalized_questions" in trimmed["normalization_report"]:
                trimmed["normalization_report"] = dict(trimmed["normalization_report"])
                trimmed["normalization_report"].pop("normalized_questions", None)
                truncation_indicators["normalization_trimmed"] = True
        if isinstance(trimmed.get("questions"), list):
            trimmed["questions"] = [dict(q) if isinstance(q, dict) else q for q in trimmed["questions"]]
            for q_item in trimmed["questions"]:
                if isinstance(q_item, dict):
                    new_subs = []
                    for sp in q_item.get("sub_questions") or []:
                        if isinstance(sp, dict):
                            sp_copy = dict(sp)
                            if isinstance(sp_copy.get("solution"), str) and len(sp_copy["solution"]) > 200:
                                sp_copy["solution"] = sp_copy["solution"][:200] + "...[TRUNCATED]"
                                sp_copy["diagnostic_preview_len"] = len(sp_copy["solution"])
                                sp_copy["diagnostic_preview_truncated"] = True
                                sp_copy["solution_truncated"] = True
                                truncation_indicators["questions_solution_trimmed"] = True
                            new_subs.append(sp_copy)
                        else:
                            new_subs.append(sp)
                    q_item["sub_questions"] = new_subs
            trimmed["questions_truncated"] = True
        trimmed["truncated"] = True
        trimmed["payload_truncated"] = True
        trimmed["original_bytes"] = len(encoded)
        trimmed["truncation_indicators"] = truncation_indicators
        raw = json.dumps(trimmed, indent=2, ensure_ascii=False)

        # Tier 2: Deterministically trim non-critical telemetry while preserving critical events & rejections
        if len(raw.encode("utf-8")) > max_bytes and isinstance(trimmed.get("telemetry"), dict):
            tel_trimmed, dropped_counts = _trim_telemetry_section(
                trimmed["telemetry"], keep_noncritical_llm=10, keep_accepted_candidates=5
            )
            trimmed["telemetry"] = tel_trimmed
            trimmed["dropped_telemetry_counts"] = dropped_counts
            truncation_indicators["telemetry_trimmed"] = (
                dropped_counts["llm_call_events_dropped"] > 0 or dropped_counts["candidate_history_dropped"] > 0
            )
            trimmed["truncation_indicators"] = truncation_indicators
            raw = json.dumps(trimmed, indent=2, ensure_ascii=False)

        # Tier 3: Minimal critical-preserving fallback
        if len(raw.encode("utf-8")) > max_bytes:
            truncation_indicators["minimal_fallback_applied"] = True
            tel_src = payload.get("telemetry") if isinstance(payload.get("telemetry"), dict) else {}
            tel_min, dropped_counts = _trim_telemetry_section(
                tel_src, keep_noncritical_llm=0, keep_accepted_candidates=0
            )
            truncation_indicators["telemetry_trimmed"] = (
                dropped_counts["llm_call_events_dropped"] > 0 or dropped_counts["candidate_history_dropped"] > 0
            )
            minimal = {
                "paper_id": payload.get("paper_id"),
                "timestamp": payload.get("timestamp"),
                "truncated": True,
                "payload_truncated": True,
                "original_bytes": len(encoded),
                "truncation_indicators": truncation_indicators,
                "dropped_telemetry_counts": dropped_counts,
                "critical_telemetry_overflow": False,
                "qa_report": payload.get("qa_report"),
                "writing_failures": payload.get("writing_failures"),
                "export_gate": payload.get("export_gate"),
                "regeneration_attempts": (payload.get("regeneration_attempts") or [])[-5:],
                "telemetry": tel_min,
            }
            raw = json.dumps(minimal, indent=2, ensure_ascii=False)
            if len(raw.encode("utf-8")) > max_bytes:
                # Progressively cap critical lists only if extreme max_bytes constraint
                for cap in (50, 20, 5):
                    tel_min_capped = dict(tel_min)
                    if isinstance(tel_min_capped.get("llm_call_events"), list):
                        ev_list = tel_min_capped["llm_call_events"]
                        if len(ev_list) > cap:
                            dropped_counts["llm_call_events_dropped"] += len(ev_list) - cap
                            tel_min_capped["llm_call_events"] = ev_list[-cap:]
                            minimal["critical_telemetry_overflow"] = True
                    if isinstance(tel_min_capped.get("candidate_history"), list):
                        c_list = tel_min_capped["candidate_history"]
                        if len(c_list) > cap:
                            dropped_counts["candidate_history_dropped"] += len(c_list) - cap
                            tel_min_capped["candidate_history"] = c_list[-cap:]
                            minimal["critical_telemetry_overflow"] = True
                    minimal["telemetry"] = tel_min_capped
                    minimal["dropped_telemetry_counts"] = dropped_counts
                    raw = json.dumps(minimal, indent=2, ensure_ascii=False)
                    if len(raw.encode("utf-8")) <= max_bytes:
                        break
            if len(raw.encode("utf-8")) > max_bytes:
                raw = json.dumps(
                    {
                        "paper_id": payload.get("paper_id"),
                        "timestamp": payload.get("timestamp"),
                        "truncated": True,
                        "payload_truncated": True,
                        "original_bytes": len(encoded),
                        "critical_telemetry_overflow": True,
                        "truncation_indicators": truncation_indicators,
                        "dropped_telemetry_counts": dropped_counts,
                    },
                    indent=2,
                    ensure_ascii=False,
                )

        # Record final persisted_bytes accurately on the trimmed JSON
        try:
            final_obj = json.loads(raw)
            if isinstance(final_obj, dict):
                final_obj["persisted_bytes"] = len(raw.encode("utf-8"))
                # One-pass adjustment if adding persisted_bytes keeps it valid
                candidate_raw = json.dumps(final_obj, indent=2, ensure_ascii=False)
                if len(candidate_raw.encode("utf-8")) <= max_bytes or max_bytes > 512:
                    raw = candidate_raw
        except Exception:
            pass

    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(raw, encoding="utf-8")
    os.replace(str(tmp_path), str(target))


def _map_evidence_refs(plans: Any, artifact: Any) -> List[Dict[str, Any]]:
    blocks = getattr(artifact, "text_blocks", None) or []
    out: List[Dict[str, Any]] = []
    for p in plans or []:
        sp_refs = []
        for sp in getattr(p, "sub_part_plans", None) or []:
            ev_refs = []
            ev_block_ids_list = getattr(sp, "evidence_block_ids", None) or ()
            ev_pages_list = getattr(sp, "evidence_pages", None) or ()
            for idx, ev in enumerate(getattr(sp, "evidence_texts", None) or ()):
                explicit_ids = ev_block_ids_list[idx] if idx < len(ev_block_ids_list) else ()
                explicit_pages = ev_pages_list[idx] if idx < len(ev_pages_list) else ()
                if explicit_ids:
                    ev_refs.append({
                        "block_id": explicit_ids[0],
                        "constituent_block_ids": list(explicit_ids),
                        "page": explicit_pages[0] if explicit_pages else None,
                        "pages": list(explicit_pages),
                        "preview": str(ev)[:160],
                    })
                else:
                    head = str(ev).strip()[:80]
                    matched = next((tb for tb in blocks if head and head in (getattr(tb, "text", "") or "")), None)
                    ev_refs.append({
                        "block_id": getattr(matched, "id", None) if matched else None,
                        "page": getattr(matched, "page", None) if matched else None,
                        "preview": str(ev)[:160],
                    })
            sp_refs.append({
                "label": getattr(sp, "label", None),
                "marks": getattr(sp, "marks", None),
                "bloom": getattr(sp, "bloom", None),
                "co": getattr(sp, "co", None),
                "topic": getattr(sp, "topic", None),
                "visual_required": getattr(sp, "visual_required", False),
                "figure_id": getattr(sp, "figure_id", None),
                "evidence_refs": ev_refs,
            })
        out.append({
            "slot_id": getattr(p, "slot_id", None),
            "module_idx": getattr(p, "module_idx", None),
            "total_marks": getattr(p, "total_marks", None),
            "partition": list(getattr(p, "partition", None) or []),
            "bloom": getattr(p, "bloom", None),
            "co": getattr(p, "co", None),
            "topic": getattr(p, "topic", None),
            "sub_parts": sp_refs,
        })
    return out


def _serialize_questions_bounded(questions: Any, max_str_len: int = DEFAULT_MAX_STR_LEN) -> Tuple[List[Dict[str, Any]], bool]:
    """Serialize generated questions with explicit per-field truncation flags."""
    out: List[Dict[str, Any]] = []
    any_truncated = False
    for q in questions or []:
        sub_items: List[Dict[str, Any]] = []
        for sp in getattr(q, "sub_questions", None) or []:
            raw_txt = str(getattr(sp, "text", "") or "")
            raw_sol_val = getattr(sp, "solution", None)
            has_sol = raw_sol_val is not None
            raw_sol = str(raw_sol_val or "")
            txt_trunc = len(raw_txt) > max_str_len
            preview_trunc = len(raw_sol) > max_str_len
            if txt_trunc or preview_trunc:
                any_truncated = True
            preview_sol = (raw_sol[:max_str_len] + "...[TRUNCATED]") if preview_trunc else raw_sol

            # Independently determine original vs persisted solution lengths & truncation
            explicit_orig_len = getattr(sp, "original_solution_len", None)
            explicit_pers_trunc = getattr(sp, "persisted_solution_truncated", None)
            persisted_sol_len: Any = len(raw_sol) if has_sol else None
            orig_sol_len: Any = explicit_orig_len if explicit_orig_len is not None else persisted_sol_len
            if explicit_pers_trunc is not None:
                persisted_sol_trunc: Any = bool(explicit_pers_trunc)
            elif not has_sol:
                persisted_sol_trunc = "unknown"
            elif explicit_orig_len is not None:
                persisted_sol_trunc = bool(int(explicit_orig_len) > len(raw_sol))
            else:
                persisted_sol_trunc = False

            sub_items.append({
                "label": getattr(sp, "label", None),
                "marks": getattr(sp, "marks", None),
                "bloom": getattr(sp, "bloom", None),
                "co": getattr(sp, "co", None),
                "topic": getattr(sp, "topic", None),
                "figure_id": getattr(sp, "figure_id", None),
                "text": (raw_txt[:max_str_len] + "...[TRUNCATED]") if txt_trunc else raw_txt,
                "text_truncated": txt_trunc,
                "solution": preview_sol,
                "solution_truncated": preview_trunc,
                "diagnostic_preview_len": len(preview_sol),
                "diagnostic_preview_truncated": preview_trunc,
                "original_solution_len": orig_sol_len,
                "persisted_solution_len": persisted_sol_len,
                "persisted_solution_truncated": persisted_sol_trunc,
                "marking_scheme": to_json_safe(getattr(sp, "marking_scheme", None) or []),
            })
        out.append({
            "slot_id": getattr(q, "slot_id", None),
            "module_idx": getattr(q, "module_idx", None),
            "marks": getattr(q, "marks", None),
            "bloom": getattr(q, "bloom", None),
            "co": getattr(q, "co", None),
            "topic": getattr(q, "topic", None),
            "is_unresolved": bool(getattr(q, "is_unresolved", False)),
            "failure_code": getattr(q, "failure_code", None),
            "failure_detail": getattr(q, "failure_detail", None),
            "sub_questions": sub_items,
        })
    return out, any_truncated


def persist_run_diagnostics(
    paper_id: str,
    context: Any,
    result: Any = None,
    export_decision: Optional[Dict[str, Any]] = None,
    runs_dir: Optional[Path] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Path], Optional[str]]:
    """Persist generation-run diagnostics safely. Returns (path, error_message)."""
    try:
        base_dir = Path(runs_dir) if runs_dir else Path(__file__).resolve().parent.parent.parent / "workspace" / "runs"
        target = base_dir / f"{paper_id}.json"

        req = getattr(context, "request", None) or {}
        plans = getattr(context, "plans", None) or []
        questions = getattr(context, "questions", None) or []
        artifact = getattr(context, "artifact", None)

        norm_rep = getattr(context, "normalization_report", None)
        if norm_rep is not None and hasattr(norm_rep, "records"):
            norm_summary = {
                "mode": getattr(norm_rep, "mode", "shadow"),
                "llm_calls": getattr(norm_rep, "llm_calls", 0),
                "elapsed_seconds": getattr(norm_rep, "elapsed_seconds", 0.0),
                "records": [r.to_dict() if hasattr(r, "to_dict") else to_json_safe(r) for r in norm_rep.records],
            }
        else:
            norm_summary = to_json_safe(norm_rep)

        questions_data, questions_truncated = _serialize_questions_bounded(questions)
        payload: Dict[str, Any] = {
            "paper_id": paper_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "course": req.get("course_code") or req.get("subject"),
            "subject": req.get("subject"),
            "department": req.get("department"),
            "assessment_type": req.get("exam_type") or req.get("assessment_type"),
            "questions_sha256": compute_questions_digest(questions),
            "questions_count": len(questions),
            "questions_truncated": questions_truncated,
            "questions": questions_data,
            "plans": _map_evidence_refs(plans, artifact),
            "writing_failures": to_json_safe(getattr(context, "writing_failures", None) or []),
            "audit_report": to_json_safe(getattr(context, "audit_report", None)),
            "refinement_report": to_json_safe(getattr(context, "refinement_report", None)),
            "qa_report": to_json_safe(getattr(result, "qa_report", None) or getattr(context, "qa_report", None)),
            "normalization_report": norm_summary,
            "export_gate": to_json_safe(export_decision),
            "evaluation_provenance": to_json_safe(
                (getattr(result, "telemetry", None) or {}).get("evaluation_provenance")
                or (getattr(context, "telemetry", None) or {}).get("evaluation_provenance")
            ),
            "telemetry": to_json_safe(getattr(result, "telemetry", None) or getattr(context, "telemetry", None) or {}),
            "regeneration_attempts": [],
        }
        if extra:
            payload["extra"] = to_json_safe(extra)

        redacted = redact_secrets(payload)
        _atomic_write_json(target, redacted, max_bytes=max_bytes)
        return target, None
    except Exception as exc:
        err = f"DIAGNOSTIC_PERSIST_ERROR:{exc.__class__.__name__}:{exc}"
        _LOG.warning("%s", err)
        return None, err


def append_regeneration_diagnostic(
    paper_id: str,
    record: Dict[str, Any],
    runs_dir: Optional[Path] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Tuple[Optional[Path], Optional[str]]:
    """Append a slot-regeneration diagnostic event to `workspace/runs/<paper_id>.json`."""
    try:
        base_dir = Path(runs_dir) if runs_dir else Path(__file__).resolve().parent.parent.parent / "workspace" / "runs"
        target = base_dir / f"{paper_id}.json"

        existing: Dict[str, Any] = {}
        if target.exists():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except ValueError:
                existing = {"paper_id": paper_id, "previous_file_corrupt": True}

        if not existing:
            existing = {"paper_id": paper_id, "timestamp": datetime.datetime.now().isoformat(), "regeneration_attempts": []}

        attempts = existing.setdefault("regeneration_attempts", [])
        if not isinstance(attempts, list):
            attempts = []
            existing["regeneration_attempts"] = attempts

        entry = redact_secrets(to_json_safe({"timestamp": datetime.datetime.now().isoformat(), **record}))
        attempts.append(entry)
        _atomic_write_json(target, existing, max_bytes=max_bytes)
        return target, None
    except Exception as exc:
        err = f"REGEN_DIAGNOSTIC_ERROR:{exc.__class__.__name__}:{exc}"
        _LOG.warning("%s", err)
        return None, err


class RunTelemetrySink:
    """Thread-safe, context-scoped per-run telemetry collector."""

    def __init__(self, run_id: Optional[str] = None) -> None:
        self.run_id = run_id or uuid.uuid4().hex
        self._lock = threading.Lock()
        self._llm_call_events: List[Dict[str, Any]] = []
        self._candidate_history: List[Dict[str, Any]] = []

    def record_llm_call(self, event: Dict[str, Any]) -> None:
        try:
            clean = redact_secrets(to_json_safe(event))
            if isinstance(clean, dict):
                with self._lock:
                    self._llm_call_events.append(clean)
        except Exception as exc:
            _LOG.debug("Telemetry record_llm_call ignored error: %s", exc)

    def record_candidate(self, record: Dict[str, Any]) -> None:
        try:
            clean = redact_secrets(to_json_safe(record))
            if isinstance(clean, dict):
                with self._lock:
                    self._candidate_history.append(clean)
        except Exception as exc:
            _LOG.debug("Telemetry record_candidate ignored error: %s", exc)

    def snapshot(self) -> Dict[str, Any]:
        try:
            with self._lock:
                events = list(self._llm_call_events)
                candidates = list(self._candidate_history)
            logical_ids = {e.get("logical_call_id") for e in events if e.get("logical_call_id")}
            providers = sorted({str(e.get("provider")) for e in events if e.get("provider")})
            models = sorted({str(e.get("model_id")) for e in events if e.get("model_id")})
            http_retries = sum(
                1 for e in events if isinstance(e.get("attempt_number"), int) and e.get("attempt_number", 1) > 1
            )
            rejected_candidates = sum(1 for c in candidates if _is_critical_candidate(c))
            return {
                "run_id": self.run_id,
                "summary": {
                    "total_llm_attempts": len(events),
                    "distinct_logical_calls": len(logical_ids),
                    "http_retry_attempts": http_retries,
                    "providers_used": providers,
                    "models_used": models,
                    "total_candidate_attempts": len(candidates),
                    "rejected_candidate_attempts": rejected_candidates,
                },
                "llm_call_events": events,
                "candidate_history": candidates,
            }
        except Exception as exc:
            _LOG.debug("Telemetry snapshot ignored error: %s", exc)
            return {"run_id": self.run_id, "llm_call_events": [], "candidate_history": [], "summary": {}}


_CURRENT_SINK: contextvars.ContextVar[Optional[RunTelemetrySink]] = contextvars.ContextVar(
    "aion_run_telemetry_sink", default=None
)
_CURRENT_CALL_CTX: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "aion_telemetry_call_ctx", default=None
)


def get_current_telemetry_sink() -> Optional[RunTelemetrySink]:
    return _CURRENT_SINK.get()


def get_current_call_context() -> Dict[str, Any]:
    ctx = _CURRENT_CALL_CTX.get()
    return dict(ctx) if isinstance(ctx, dict) else {}


@contextlib.contextmanager
def run_telemetry_scope(run_id: Optional[str] = None) -> Iterator[RunTelemetrySink]:
    """Bind a fresh RunTelemetrySink to the current contextvars execution scope."""
    sink = RunTelemetrySink(run_id=run_id)
    token = _CURRENT_SINK.set(sink)
    try:
        yield sink
    finally:
        _CURRENT_SINK.reset(token)


@contextlib.contextmanager
def telemetry_call_scope(
    agent: str,
    question_label: Optional[str] = None,
    slot_id: Optional[str] = None,
    attempt_index: Optional[int] = None,
    logical_call_id: Optional[str] = None,
) -> Iterator[str]:
    """Bind logical call metadata (shared across HTTP retries) to the current contextvars scope."""
    call_id = logical_call_id or uuid.uuid4().hex
    payload = {
        "logical_call_id": call_id,
        "agent": agent,
        "question_label": question_label,
        "slot_id": slot_id,
        "candidate_attempt_index": attempt_index,
    }
    token = _CURRENT_CALL_CTX.set(payload)
    try:
        yield call_id
    finally:
        _CURRENT_CALL_CTX.reset(token)


def record_llm_call_event(
    *,
    endpoint_name: Optional[str],
    provider: Optional[str],
    model_id: Optional[str],
    attempt_number: int,
    outcome: str,
    http_status: Optional[int] = None,
    latency_ms: Optional[float] = None,
    fallback_from_endpoint: Optional[str] = None,
    error_detail: Optional[str] = None,
    logical_call_id: Optional[str] = None,
) -> None:
    """Safely record an individual HTTP/transport LLM attempt in the active RunTelemetrySink."""
    try:
        sink = _CURRENT_SINK.get()
        if sink is None:
            return
        ctx = get_current_call_context()
        resolved_logical_id = logical_call_id or ctx.get("logical_call_id") or uuid.uuid4().hex
        resolved_provider = (str(provider).strip() if provider is not None else "") or "unknown"
        resolved_model = (str(model_id).strip() if model_id is not None else "") or "unknown"
        event: Dict[str, Any] = {
            "attempt_record_id": uuid.uuid4().hex,
            "call_id": resolved_logical_id,
            "logical_call_id": resolved_logical_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "agent": ctx.get("agent"),
            "question_label": ctx.get("question_label"),
            "subpart_label": ctx.get("question_label"),
            "slot_id": ctx.get("slot_id"),
            "candidate_attempt_index": ctx.get("candidate_attempt_index"),
            "attempt_idx": ctx.get("candidate_attempt_index"),
            "endpoint_name": (str(endpoint_name).strip() if endpoint_name is not None else "") or "unknown",
            "provider": resolved_provider,
            "model_id": resolved_model,
            "attempt_number": attempt_number,
            "http_status": http_status,
            "outcome": outcome,
            "latency_ms": round(latency_ms, 2) if isinstance(latency_ms, (int, float)) else None,
            "fallback_from_endpoint": fallback_from_endpoint,
            "error_detail": error_detail,
        }
        sink.record_llm_call(event)
    except Exception as exc:
        _LOG.debug("record_llm_call_event ignored error: %s", exc)


def record_candidate_attempt(
    *,
    agent: str,
    question_label: Optional[str],
    attempt_index: int,
    status: str,
    logical_call_id: Optional[str] = None,
    slot_id: Optional[str] = None,
    rejection_reason: Optional[str] = None,
    error: Optional[str] = None,
    candidate_sha256: Optional[str] = None,
    duplicate_detected: bool = False,
    matched_duplicate_prefix: Optional[str] = None,
    candidate_preview: Optional[str] = None,
) -> None:
    """Safely record a semantic candidate generation/refinement attempt."""
    try:
        sink = _CURRENT_SINK.get()
        if sink is None:
            return
        ctx = get_current_call_context()
        resolved_logical_id = logical_call_id or ctx.get("logical_call_id")
        record: Dict[str, Any] = {
            "candidate_record_id": uuid.uuid4().hex,
            "call_id": resolved_logical_id,
            "logical_call_id": resolved_logical_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "agent": agent,
            "question_label": question_label,
            "slot_id": slot_id,
            "attempt_index": attempt_index,
            "status": status,
            "rejection_reason": rejection_reason,
            "duplicate_detected": bool(duplicate_detected),
            "matched_duplicate_prefix": str(matched_duplicate_prefix)[:120] if matched_duplicate_prefix else None,
            "candidate_preview": str(candidate_preview)[:240] if candidate_preview else None,
            "error": error,
            "candidate_sha256": candidate_sha256,
        }
        sink.record_candidate(record)
    except Exception as exc:
        _LOG.debug("record_candidate_attempt ignored error: %s", exc)
