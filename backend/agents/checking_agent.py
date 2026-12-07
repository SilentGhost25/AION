"""Fail-closed CheckingAgent enforcing completeness ledger, visual assets, and marks."""

from __future__ import annotations

from typing import List, Set

from backend.visuals.audit import audit_visual_asset, text_requires_visual_asset

from .contracts import AgentContext, AgentResult, QAReport
from .dedup import audit_paper_duplicates


class CheckingAgent:
    name = "checking"

    def run(self, context: AgentContext) -> AgentResult:
        planned = len(context.plans)
        generated = len(context.questions)
        blocked_reasons: List[str] = []
        degraded_reasons: List[str] = []
        unresolved_slots: List[str] = [f.slot_id for f in context.writing_failures]

        if context.writing_failures:
            blocked_reasons.append("WRITING_FAILURES")

        expected_ids = {p.slot_id for p in context.plans}
        actual_ids: Set[str] = set()
        validated_count = 0

        for q in context.questions:
            if q.slot_id in actual_ids:
                blocked_reasons.append(f"DUPLICATE_SLOT:{q.slot_id}")
                continue
            actual_ids.add(q.slot_id)

            if q.is_unresolved:
                if q.slot_id not in unresolved_slots:
                    unresolved_slots.append(q.slot_id)
                blocked_reasons.append(f"UNRESOLVED_SLOT:{q.slot_id}")
                continue

            if not q.sub_questions or sum(sp.marks for sp in q.sub_questions) != q.marks:
                blocked_reasons.append(f"MARKS_MISMATCH:{q.slot_id}")
                continue

            # Visual asset validation (parent & subparts independently)
            vis_ok = True
            if q.references_image or q.image_path:
                ok_img, img_err = audit_visual_asset(q.image_path, expected_sha256=q.image_sha256)
                if not ok_img:
                    blocked_reasons.append(f"MISSING_VISUAL_ASSET:parent:{img_err}")
                    vis_ok = False
            for sp in q.sub_questions:
                sp_ref = text_requires_visual_asset(sp.text)
                if sp.image_path or sp.figure_id or sp_ref:
                    if not sp.image_path:
                        blocked_reasons.append(f"MISSING_VISUAL_ASSET:subpart_{sp.label}:missing_path")
                        vis_ok = False
                    else:
                        ok_sp, sp_err = audit_visual_asset(sp.image_path, expected_sha256=sp.image_sha256)
                        if not ok_sp:
                            blocked_reasons.append(f"MISSING_VISUAL_ASSET:subpart_{sp.label}:{sp_err}")
                            vis_ok = False
            if vis_ok:
                validated_count += 1

        missing = sorted(expected_ids - actual_ids)
        for mid in missing:
            blocked_reasons.append(f"MISSING_EXPECTED_SLOT:{mid}")
            if mid not in unresolved_slots:
                unresolved_slots.append(mid)

        if context.audit_report and context.audit_report.degraded_mode:
            degraded_reasons.append("UNVERIFIED_EVALUATION")

        dup_defects = audit_paper_duplicates(context.questions)
        for d in dup_defects:
            blocked_reasons.append(d)

        if blocked_reasons:
            status = "BLOCKED"
        elif degraded_reasons:
            status = "DEGRADED"
        else:
            status = "OK"

        qa = QAReport(
            status=status,
            planned_slots=planned,
            generated_slots=generated,
            validated_slots=validated_count,
            resolved_slots=validated_count,
            unresolved_slots=unresolved_slots,
            blocked_reasons=blocked_reasons,
            degraded_reasons=degraded_reasons,
        )
        context.qa_report = qa
        return AgentResult(
            success=True,
            payload=qa,
            telemetry={"status": status, "planned": planned, "validated": validated_count},
        )
