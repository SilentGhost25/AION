# Phase 17F — Observability Implementation Report

**Date:** 2026-12-06  
**Workspace:** `AION_API_SIDE_APP` (Original `AION` untouched at `207e3278`)  
**Status:** COMPLETED (`144 passed in 16.06s`)

---

## 1. Scope & Design

Phase 17F implements the Phase 17D/17E context-scoped observability architecture without modifying any question-generation prompts, duplicate thresholds, `EvaluationAgent` audit logic, `QuestionNormalizer` (`_enable_rewrite == False`), or export gates.

### Modified Files
- `backend/diagnostics/run_diagnostics.py`
  - Added `RunTelemetrySink` (thread-safe collector), `run_telemetry_scope()`, `telemetry_call_scope()`, `record_llm_call_event()`, and `record_candidate_attempt()` using `contextvars` for concurrent request isolation and `try/finally` cleanup.
  - Normalized missing `endpoint_name`, `provider`, and `model_id` to explicit `"unknown"` rather than inventing defaults.
  - Added `original_solution_len` and `persisted_solution_len` alongside `solution_truncated` in `_serialize_questions_bounded()` and updated `persisted_solution_len` during overflow trimming.
  - Implemented 3-tier deterministic `512 KiB` trimming in `_atomic_write_json()` retaining critical failure/provider-selection events and candidate rejection metadata while recording `truncated`, `payload_truncated`, `original_bytes`, `persisted_bytes`, `truncation_indicators`, `dropped_telemetry_counts`, and `critical_telemetry_overflow`.
  - Persisted `evaluation_provenance` in `persist_run_diagnostics()`.
- `backend/llm/api_client.py` & `backend/llm/key_pool.py`
  - Preserved `.call(...) -> str` signatures and return contracts.
  - Recorded per-HTTP-attempt `LLMCallEvent`s with distinct `attempt_record_id`s, shared `call_id` / `logical_call_id`, actual selected `endpoint_name`, `provider`, `model_id`, `http_status`, `outcome`, `latency_ms`, and `fallback_from_endpoint`.
- `backend/agents/writing_agent.py` & `backend/agents/refinement_agent.py`
  - Wrapped candidate attempts in `telemetry_call_scope()` and recorded `CandidateAttemptRecord`s (`accepted`, `rejected`, `error`) with `rejection_reason`, `duplicate_detected`, `matched_duplicate_prefix`, bounded `candidate_preview`, and `candidate_sha256`.
- `backend/agents/evaluation_agent.py`
  - Wrapped batch LLM call in `telemetry_call_scope(agent="evaluation")`.
  - Emitted `evaluation_provenance` (`contract_version="17C-v1-baseline"`, `evidence_text_supplied=False`, `solutions_supplied=False`, `evaluated_slots`) without altering evaluation verdicts.
- `backend/agents/orchestrator.py`
  - Wrapped `AgentOrchestrator.run()` in `run_telemetry_scope()` and attached `run_id`, `llm_summary`, `llm_call_events`, `candidate_history`, and `evaluation_provenance` to `context.telemetry` in `finally`.

## 2. Safety Invariants Verified
- `QuestionNormalizer()._enable_rewrite == False`
- Original `AION` clean at `207e3278`
- Existing `131` unit/integration tests pass unchanged.
