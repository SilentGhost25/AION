"""EvaluationAgent: deterministic local checks + batch API semantic audit."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List

from backend.bloom.validator import (
    check_vtu_question_hygiene,
    evaluate_cognitive_demand,
    is_exact_slot_compliant,
    validate_singular_directive,
)
from backend.diagnostics.run_diagnostics import telemetry_call_scope
from backend.visuals.audit import text_requires_visual_asset

from .contracts import AgentContext, AgentResult, AuditReport, SlotVerdict
from .dedup import is_semantic_duplicate


def _parse_batch_verdicts(raw: Any) -> List[Dict[str, Any]]:
    txt = (raw or "").strip() if isinstance(raw, str) else json.dumps(raw)
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", txt, re.DOTALL | re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict) and isinstance(obj.get("verdicts"), list):
            return obj["verdicts"]
        if isinstance(obj, list):
            return obj
    except ValueError:
        pass
    return []


class EvaluationAgent:
    name = "evaluation"

    def __init__(self, api_client: Any) -> None:
        self._client = api_client

    def run(self, context: AgentContext) -> AgentResult:
        start = time.monotonic()
        verdicts: List[SlotVerdict] = []
        passed_locally = []

        for q in context.questions:
            local_fail = None
            seen_siblings: List[str] = []
            for sp in q.sub_questions:
                ok_hyg, hyg_code, hyg_msg = check_vtu_question_hygiene(sp.text, sp.marks)
                if not ok_hyg:
                    local_fail = (hyg_code or "HYGIENE_VIOLATION", f"SubPart ({sp.label}): {hyg_msg}", (sp.label,))
                    break
                ok_b, msg_b = is_exact_slot_compliant(sp.text, sp.bloom)
                if not ok_b:
                    local_fail = ("BLOOM_MISMATCH", f"SubPart ({sp.label}): {msg_b}", (sp.label,))
                    break
                ok_d, msg_d = validate_singular_directive(sp.text)
                if not ok_d:
                    local_fail = ("VERB_TASK_MISMATCH", f"SubPart ({sp.label}): {msg_d}", (sp.label,))
                    break
                dem, msg_dem = evaluate_cognitive_demand(sp.text, sp.bloom)
                if dem != "PASS":
                    local_fail = ("BLOOM_DEPTH_MISMATCH", f"SubPart ({sp.label}): {msg_dem}", (sp.label,))
                    break
                if not sp.image_path and text_requires_visual_asset(sp.text):
                    local_fail = ("UNPLANNED_VISUAL_REFERENCE", f"SubPart ({sp.label}): references an unattached diagram.", (sp.label,))
                    break
                is_dup, _ = is_semantic_duplicate(sp.text, seen_siblings, threshold=0.58)
                if is_dup:
                    local_fail = ("SIBLING_SIMILARITY", f"SubPart ({sp.label}): duplicates sibling subpart.", (sp.label,))
                    break
                seen_siblings.append(sp.text)
            if local_fail:
                verdicts.append(
                    SlotVerdict(
                        slot_id=q.slot_id,
                        verdict="fail",
                        source="local",
                        reason_code=local_fail[0],
                        detail=local_fail[1],
                        affected_subparts=local_fail[2],
                    )
                )
            else:
                passed_locally.append(q)

        degraded = False
        api_calls = 0
        any_evidence_supplied = False
        slot_evidence_supplied: Dict[str, bool] = {}
        grounding_by_slot: Dict[str, str] = {}
        if passed_locally:
            plans_by_slot = {p.slot_id: p for p in (context.plans or [])}
            items = []
            for q in passed_locally:
                q_plan = plans_by_slot.get(q.slot_id)
                sp_plans_by_lbl = {
                    sp_p.label.strip().lower(): sp_p
                    for sp_p in (q_plan.sub_part_plans if q_plan else [])
                }
                parent_topic = (q_plan.topic if q_plan and q_plan.topic else None) or q.topic
                sub_items = []
                q_has_ev = False
                for sp in q.sub_questions:
                    sp_plan = sp_plans_by_lbl.get(sp.label.strip().lower())
                    sp_topic = (
                        (sp_plan.topic if sp_plan and sp_plan.topic else None)
                        or sp.topic
                        or parent_topic
                    )
                    raw_ev_texts = list(getattr(sp_plan, "evidence_texts", ()) or ()) if sp_plan else []
                    bounded_ev = [str(e)[:280] for e in raw_ev_texts[:3] if str(e).strip()]
                    raw_ev_ids = list(getattr(sp_plan, "evidence_block_ids", ()) or ()) if sp_plan else []
                    ev_refs = [list(b) for b in raw_ev_ids[:3]]
                    if bounded_ev:
                        q_has_ev = True
                        any_evidence_supplied = True
                    sub_items.append({
                        "label": sp.label,
                        "marks": sp.marks,
                        "text": sp.text,
                        "topic": sp_topic,
                        "subpart_topic": sp_topic,
                        "synthetic_inputs_allowed": bool(sp.bloom == "L3"),
                        "evidence_available": bool(bounded_ev),
                        "evidence_refs": ev_refs,
                        "evidence_texts": bounded_ev,
                    })
                slot_evidence_supplied[q.slot_id] = q_has_ev
                items.append({
                    "slot_id": q.slot_id,
                    "parent_topic": parent_topic,
                    "bloom": q.bloom,
                    "sub_questions": sub_items,
                })
            prompt = (
                "Audit these exam questions for VTU academic & structural validity.\n"
                "Check for: OFF_TOPIC, UNSUPPORTED_CLAIM, FACTUAL_ERROR, TRIVIAL_OR_AMBIGUOUS, "
                "or SIBLING_DEPENDENCE (subparts depending on each other).\n"
                "For OFF_TOPIC, evaluate EACH subpart against its own sub_questions[i].topic "
                "(sub_questions[i].subpart_topic) and its OWN sub_questions[i].evidence_texts. "
                "IMPORTANT: parent_topic is ONLY the topic of subpart (a) (used as fallback when subpart_topic is empty); "
                "subparts within a question frequently cover distinct syllabus topics with disjoint evidence. "
                "NEVER flag OFF_TOPIC because sub_questions[i].subpart_topic differs from parent_topic when its own evidence_texts support it.\n"
                "For L3 questions with synthetic_inputs_allowed=true, explicitly framed hypothetical exercise inputs are valid if the underlying method matches evidence_texts.\n"
                "Distinguish grounding_status: GROUNDED | UNSUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE | UNVERIFIED.\n"
                "Keep topic relevance separate from factual grounding. If evidence_available is false or too sparse to judge, use grounding_status='INSUFFICIENT_EVIDENCE' and verdict='unverified' rather than guessing.\n"
                "Return JSON: {\"verdicts\": [{\"slot_id\": \"...\", \"verdict\": \"pass|fail|unverified\", "
                "\"grounding_status\": \"GROUNDED|UNSUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE|UNVERIFIED\", "
                "\"reason_code\": \"OFF_TOPIC|UNSUPPORTED_CLAIM|FACTUAL_ERROR|TRIVIAL_OR_AMBIGUOUS|SIBLING_DEPENDENCE|INSUFFICIENT_EVIDENCE|null\", \"detail\": \"...\"}]}\n"
                f"Questions:\n{json.dumps(items, indent=2)}"
            )
            try:
                api_calls = 1
                with telemetry_call_scope(agent=self.name):
                    raw = self._client.call(prompt=prompt, schema={"type": "object"}, temperature=0.0)
                by_id = {v.get("slot_id"): v for v in _parse_batch_verdicts(raw) if isinstance(v, dict)}
                for q in passed_locally:
                    entry = by_id.get(q.slot_id)
                    if not entry:
                        grounding_by_slot[q.slot_id] = "UNVERIFIED"
                        verdicts.append(SlotVerdict(slot_id=q.slot_id, verdict="unverified", source="api", detail="missing from batch"))
                        degraded = True
                        continue
                    v_str = str(entry.get("verdict", "")).lower()
                    g_status = str(entry.get("grounding_status") or "").upper()
                    if g_status == "UNSUPPORTED_CLAIM":
                        g_status = "UNSUPPORTED"
                    if not g_status:
                        g_status = "UNVERIFIED" if v_str == "unverified" else ("UNSUPPORTED" if v_str == "fail" else "GROUNDED")
                    grounding_by_slot[q.slot_id] = g_status
                    if v_str == "unverified" or g_status in ("INSUFFICIENT_EVIDENCE", "UNVERIFIED"):
                        degraded = True
                        verdicts.append(
                            SlotVerdict(
                                slot_id=q.slot_id,
                                verdict="unverified",
                                source="api",
                                reason_code=str(entry.get("reason_code") or g_status),
                                detail=str(entry.get("detail") or f"Evaluation {g_status.lower()}"),
                            )
                        )
                    elif v_str == "fail":
                        default_rc = "FACTUAL_ERROR" if g_status == "CONTRADICTED" else (
                            "UNSUPPORTED_CLAIM" if g_status == "UNSUPPORTED" else "OFF_TOPIC"
                        )
                        verdicts.append(
                            SlotVerdict(
                                slot_id=q.slot_id,
                                verdict="fail",
                                source="api",
                                reason_code=str(entry.get("reason_code") or default_rc),
                                detail=str(entry.get("detail") or "Flagged by semantic evaluator"),
                            )
                        )
                    else:
                        verdicts.append(SlotVerdict(slot_id=q.slot_id, verdict="pass", source="api"))
            except Exception as exc:
                degraded = True
                for q in passed_locally:
                    grounding_by_slot[q.slot_id] = "UNVERIFIED"
                    verdicts.append(SlotVerdict(slot_id=q.slot_id, verdict="unverified", source="api", detail=str(exc)))

        report = AuditReport(
            verdicts=verdicts,
            degraded_mode=degraded,
            api_calls=api_calls,
            elapsed_seconds=round(time.monotonic() - start, 3),
        )
        plans_by_slot = {p.slot_id: p for p in (context.plans or [])}
        verdicts_by_slot = {v.slot_id: v for v in verdicts}
        evaluated_slots = []
        for q in context.questions:
            q_plan = plans_by_slot.get(q.slot_id)
            ev_block_ids = []
            ev_pages = []
            for sp_p in (q_plan.sub_part_plans if q_plan else []):
                ev_block_ids.extend(list(getattr(sp_p, "evidence_block_ids", ()) or ()))
                ev_pages.extend(list(getattr(sp_p, "evidence_pages", ()) or ()))
            v = verdicts_by_slot.get(q.slot_id)
            evaluated_slots.append({
                "slot_id": q.slot_id,
                "subpart_labels": [sp.label for sp in q.sub_questions],
                "evidence_block_ids": ev_block_ids,
                "evidence_pages": ev_pages,
                "evidence_text_supplied": bool(slot_evidence_supplied.get(q.slot_id, False)),
                "solutions_supplied": False,
                "verdict": v.verdict if v else None,
                "grounding_status": grounding_by_slot.get(q.slot_id),
                "source": v.source if v else None,
                "reason_code": v.reason_code if v else None,
            })
        evaluation_provenance = {
            "contract_version": "17I-v2-evidence-aware" if any_evidence_supplied else "17C-v1-baseline",
            "agent_identity": self.name,
            "evidence_text_supplied": any_evidence_supplied,
            "solutions_supplied": False,
            "degraded": degraded,
            "api_calls": api_calls,
            "evaluated_slots": evaluated_slots,
        }
        return AgentResult(
            success=True,
            payload=report,
            telemetry={
                "evaluated": len(verdicts),
                "failures": sum(1 for v in verdicts if v.failed),
                "degraded": degraded,
                "evaluation_provenance": evaluation_provenance,
            },
        )
