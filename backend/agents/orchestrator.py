"""Clean 5-Agent Sequential Orchestrator (replaces pipeline_bridge.py)."""

from __future__ import annotations

import time
from typing import Any

from backend.diagnostics.run_diagnostics import run_telemetry_scope

from .checking_agent import CheckingAgent
from .contracts import AgentContext, OrchestratorResult
from .evaluation_agent import EvaluationAgent
from .planning_agent import PlanningAgent
from .question_normalizer import QuestionNormalizer
from .refinement_agent import RefinementAgent
from .writing_agent import WritingAgent


class AgentOrchestrator:
    def __init__(self, api_client: Any, max_write_attempts: int = 3) -> None:
        self.planning = PlanningAgent()
        self.writing = WritingAgent(api_client=api_client, max_attempts=max_write_attempts)
        self.normalizer = QuestionNormalizer(api_client=api_client)
        self.evaluation = EvaluationAgent(api_client=api_client)
        self.refinement = RefinementAgent(api_client=api_client)
        self.checking = CheckingAgent()

    def run(self, context: AgentContext) -> OrchestratorResult:
        start = time.monotonic()
        with run_telemetry_scope() as tel_sink:
            try:
                p_res = self.planning.run(context)
                if not p_res.success:
                    return OrchestratorResult(
                        False, "FAILED", [], None, context.telemetry, p_res.failure_code, p_res.failure_detail
                    )
                context.plans = p_res.payload
                context.telemetry["planning"] = p_res.telemetry

                w_res = self.writing.run(context)
                questions, failures = w_res.payload
                context.questions = questions
                context.writing_failures = failures
                context.telemetry["writing"] = w_res.telemetry
                context.telemetry["writing_failures"] = [
                    {"slot_id": f.slot_id, "failure_code": f.failure_code, "failure_detail": f.failure_detail}
                    for f in failures
                ]

                if context.plans:
                    n_res = self.normalizer.run(context)
                    context.normalization_report = n_res.payload
                    context.telemetry["normalization"] = n_res.telemetry

                if context.questions:
                    e_res = self.evaluation.run(context)
                    context.audit_report = e_res.payload
                    context.telemetry["evaluation"] = e_res.telemetry
                    if isinstance(e_res.telemetry, dict) and "evaluation_provenance" in e_res.telemetry:
                        context.telemetry["evaluation_provenance"] = e_res.telemetry["evaluation_provenance"]

                    r_res = self.refinement.run(context)
                    context.refinement_report = r_res.payload
                    context.telemetry["refinement"] = r_res.telemetry

                c_res = self.checking.run(context)
                qa = c_res.payload
                context.telemetry["checking"] = c_res.telemetry
                context.telemetry["total_elapsed_seconds"] = round(time.monotonic() - start, 3)
            finally:
                try:
                    snap = tel_sink.snapshot()
                    context.telemetry["run_id"] = snap.get("run_id")
                    context.telemetry["llm_summary"] = snap.get("summary")
                    context.telemetry["llm_call_events"] = snap.get("llm_call_events", [])
                    context.telemetry["candidate_history"] = snap.get("candidate_history", [])
                except Exception:
                    pass

        return OrchestratorResult(
            success=(qa.status in ("OK", "DEGRADED")),
            paper_status=qa.status,
            questions=context.questions,
            qa_report=qa,
            telemetry=context.telemetry,
        )
