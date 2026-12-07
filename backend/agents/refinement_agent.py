"""Timeout-safe RefinementAgent: repairs flagged questions without mutating original on failure."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.diagnostics.run_diagnostics import record_candidate_attempt, telemetry_call_scope

from backend.bloom.validator import (
    evaluate_cognitive_demand,
    is_exact_slot_compliant,
    validate_singular_directive,
)
from backend.export.math_norm import normalize_math_text
from backend.visuals.audit import text_requires_visual_asset

from .dedup import is_semantic_duplicate
from .writing_agent import _normalize_scheme

from .contracts import (
    AgentContext,
    AgentResult,
    GeneratedQuestion,
    RefinementOutcome,
    RefinementReport,
    SlotVerdict,
    SubPart,
)


def _classify_caller_exception(exc: Exception) -> Tuple[str, str]:
    msg = str(exc) or exc.__class__.__name__
    lower = msg.lower()
    if isinstance(exc, TimeoutError) or "timeout" in lower or "timed out" in lower:
        return "CALLER_TIMEOUT", msg
    return "CALLER_ERROR", msg


def _parse_json_obj(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    txt = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", txt, re.DOTALL | re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


class RefinementAgent:
    name = "refinement"

    def __init__(self, api_client: Any, max_attempts: int = 2) -> None:
        self._client = api_client
        self._max_attempts = max_attempts

    def _repair_question(
        self,
        original: GeneratedQuestion,
        verdict: SlotVerdict,
        evidence_by_label: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> Tuple[Optional[GeneratedQuestion], Optional[Tuple[str, str]]]:
        caller_error: Optional[Tuple[str, str]] = None
        ev_map = evidence_by_label or {}
        last_err: Optional[str] = None
        for attempt in range(1, self._max_attempts + 1):
            sp_desc = [
                {
                    "label": sp.label,
                    "marks": sp.marks,
                    "bloom": sp.bloom,
                    "topic": sp.topic,
                    "visual_required": bool(sp.image_path),
                    "text": sp.text,
                    "evidence": [e[:240] for e in ev_map.get(sp.label, ())[:2]],
                }
                for sp in original.sub_questions
            ]
            fb_block = f"\n[CORRECTION REQUIRED FROM PREVIOUS ATTEMPT]\n{last_err}\n" if last_err else ""
            prompt = (
                f"Repair this VTU exam question ({original.slot_id}) to fix: [{verdict.reason_code}] {verdict.detail}\n"
                f"Keep marks, labels, Bloom levels, topics, and visual state unchanged.\n"
                f"Each subpart MUST start with ONE approved verb for its bloom level (single directive only; never start with 'Consider', 'Given', 'A/An'), "
                f"and if visual_required is true MUST start with 'With reference to the given diagram, ...'.\n"
                f"For L4 subparts, explicitly include comparative dimensions or structural relationships (e.g. 'compare ...', 'relationship between ...', 'effect of ... on ...').\n"
                f"For L5 subparts, explicitly include evaluation criteria, requirements, or trade-off context.\n"
                f"Do NOT introduce figure/diagram references when visual_required is false, and do NOT make subparts duplicate each other.\n"
                f"Original sub_questions & syllabus evidence:\n{json.dumps(sp_desc, indent=2)}\n"
                f"{fb_block}"
                "Return JSON: {\"sub_parts\": [{\"label\": \"a\", \"text\": \"...\", \"solution\": \"...\", \"marking_scheme\": [{\"criterion\": \"...\", \"marks\": int}]}]}"
            )
            with telemetry_call_scope(agent=self.name, slot_id=original.slot_id, attempt_index=attempt) as logical_call_id:
                try:
                    raw = self._client.call(prompt=prompt, schema={"type": "object"}, temperature=0.1)
                except Exception as exc:
                    caller_error = _classify_caller_exception(exc)
                    record_candidate_attempt(
                        agent=self.name,
                        question_label=None,
                        slot_id=original.slot_id,
                        attempt_index=attempt,
                        status="error",
                        rejection_reason=caller_error[0],
                        error=caller_error[1],
                        logical_call_id=logical_call_id,
                    )
                    break

                cand_sha = hashlib.sha256(str(raw).encode("utf-8", errors="ignore")).hexdigest()[:16]
                parsed = _parse_json_obj(raw)
                if not parsed or not isinstance(parsed.get("sub_parts"), list):
                    last_err = "Response was not valid JSON with 'sub_parts' list."
                    record_candidate_attempt(
                        agent=self.name,
                        question_label=None,
                        slot_id=original.slot_id,
                        attempt_index=attempt,
                        status="rejected",
                        rejection_reason="JSON_PARSE_FAILURE",
                        candidate_sha256=cand_sha,
                        logical_call_id=logical_call_id,
                    )
                    continue

                by_lbl = {str(item.get("label", "")).lower(): item for item in parsed["sub_parts"] if isinstance(item, dict)}
                new_sps: List[SubPart] = []
                ok = True
                rej_code = "REFINEMENT_VALIDATION_FAILURE"
                dup_detected = False
                dup_prefix: Optional[str] = None
                for orig_sp in original.sub_questions:
                    rep = by_lbl.get(orig_sp.label.lower())
                    if not rep:
                        new_sps.append(copy.deepcopy(orig_sp))
                        continue
                    new_text = normalize_math_text(str(rep.get("text") or "").strip())
                    new_sol = normalize_math_text(str(rep.get("solution") or orig_sp.solution).strip())
                    raw_scheme = _normalize_scheme(rep.get("marking_scheme"), orig_sp.marks) or orig_sp.marking_scheme
                    if not orig_sp.image_path and not orig_sp.figure_id and text_requires_visual_asset(new_text):
                        ok = False
                        rej_code = "UNPLANNED_VISUAL_REFERENCE"
                        last_err = f"Subpart ({orig_sp.label}) has visual_required=false and must not reference a diagram."
                        break
                    ok_b, msg_b = is_exact_slot_compliant(new_text, orig_sp.bloom)
                    ok_d, msg_d = validate_singular_directive(new_text)
                    dem, msg_dem = evaluate_cognitive_demand(new_text, orig_sp.bloom)
                    if not (ok_b and ok_d and dem == "PASS"):
                        ok = False
                        rej_code = "BLOOM_OR_DEMAND_FAILURE"
                        last_err = f"Subpart ({orig_sp.label}) failed {orig_sp.bloom} check: {msg_b if not ok_b else (msg_d if not ok_d else msg_dem)}"
                        break
                    cand_sp = SubPart(
                        label=orig_sp.label,
                        marks=orig_sp.marks,
                        text=new_text,
                        topic=orig_sp.topic,
                        solution=new_sol,
                        marking_scheme=list(raw_scheme),
                        bloom=orig_sp.bloom,
                        co=orig_sp.co,
                        figure_id=orig_sp.figure_id,
                        image_path=orig_sp.image_path,
                        figure_caption=orig_sp.figure_caption,
                        image_sha256=orig_sp.image_sha256,
                    )
                    sp_valid, sp_err = cand_sp.validate()
                    if not sp_valid:
                        ok = False
                        rej_code = "SCHEMA_VALIDATION_FAILURE"
                        last_err = f"Subpart ({orig_sp.label}) schema error: {sp_err}"
                        break
                    is_dup_sib, matched_sib = is_semantic_duplicate(cand_sp.text, [s.text for s in new_sps], threshold=0.58)
                    if is_dup_sib:
                        ok = False
                        rej_code = "DUPLICATE_QUESTION"
                        dup_detected = True
                        dup_prefix = (matched_sib or "")[:120]
                        last_err = f"Subpart ({orig_sp.label}) duplicated sibling subpart."
                        break
                    new_sps.append(cand_sp)

                if ok:
                    record_candidate_attempt(
                        agent=self.name,
                        question_label=None,
                        slot_id=original.slot_id,
                        attempt_index=attempt,
                        status="accepted",
                        candidate_sha256=cand_sha,
                        candidate_preview=str(raw)[:240],
                        logical_call_id=logical_call_id,
                    )
                    cand_q = copy.deepcopy(original)
                    cand_q.sub_questions = new_sps
                    # Preserve original visual contract
                    cand_q.references_image = bool(original.references_image)
                    cand_q.is_unresolved = False
                    cand_q.failure_code = None
                    cand_q.failure_detail = None
                    return cand_q, None

                record_candidate_attempt(
                    agent=self.name,
                    question_label=None,
                    slot_id=original.slot_id,
                    attempt_index=attempt,
                    status="rejected",
                    rejection_reason=rej_code,
                    duplicate_detected=dup_detected,
                    matched_duplicate_prefix=dup_prefix,
                    candidate_preview=str(raw)[:240],
                    candidate_sha256=cand_sha,
                    logical_call_id=logical_call_id,
                )

        return None, caller_error

    def run(self, context: AgentContext) -> AgentResult:
        start = time.monotonic()
        verdicts_by_slot: Dict[str, List[SlotVerdict]] = {}
        for v in (context.audit_report.verdicts if context.audit_report else []):
            verdicts_by_slot.setdefault(v.slot_id, []).append(v)

        outcomes: List[RefinementOutcome] = []
        repaired_questions: List[GeneratedQuestion] = []
        unresolved: List[str] = []
        llm_repairs = 0

        plans_by_slot = {p.slot_id: p for p in (context.plans or [])}
        for q in context.questions:
            failed = [v for v in verdicts_by_slot.get(q.slot_id, []) if v.failed]
            if not failed:
                repaired_questions.append(q)
                continue

            q_plan = plans_by_slot.get(q.slot_id)
            ev_by_lbl = {
                sp_p.label: tuple(sp_p.evidence_texts)
                for sp_p in (q_plan.sub_part_plans if q_plan else [])
            }
            current_q = q
            slot_ok = True
            for fv in failed:
                repaired, caller_err = self._repair_question(current_q, fv, evidence_by_label=ev_by_lbl)
                if repaired is not None:
                    current_q = repaired
                    llm_repairs += 1
                    outcomes.append(RefinementOutcome(q.slot_id, True, "llm", fv.reason_code or "FAIL"))
                else:
                    slot_ok = False
                    err_code = caller_err[0] if caller_err else "LLM_REPAIR_FAILED"
                    err_detail = caller_err[1] if caller_err else "Repair validation failed"
                    outcomes.append(RefinementOutcome(q.slot_id, False, "none", fv.reason_code or "FAIL", err_code, err_detail))

            if slot_ok:
                repaired_questions.append(current_q)
            else:
                q.is_unresolved = True
                q.failure_code = outcomes[-1].reason_out
                q.failure_detail = outcomes[-1].detail
                unresolved.append(q.slot_id)
                repaired_questions.append(q)

        context.questions = repaired_questions
        context.unresolved_slots = unresolved
        report = RefinementReport(
            outcomes=outcomes,
            repaired_questions=repaired_questions,
            unresolved_slots=unresolved,
            llm_repairs=llm_repairs,
            elapsed_seconds=round(time.monotonic() - start, 3),
        )
        return AgentResult(
            success=True,
            payload=report,
            telemetry={"flagged": len(outcomes), "resolved": len(repaired_questions) - len(unresolved), "unresolved": len(unresolved)},
        )
