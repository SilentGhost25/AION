# Phase 17D — Observability Contract Design (Design Only)

**Date:** 2026-12-06  
**Mode:** Strictly **DESIGN ONLY** (zero production code, prompt, validator, or diagnostic schema modifications; zero LLM/provider calls; zero generation/regeneration runs).  
**Referenced Baseline Docs:** Phase 17A (`docs/PHASE17A_MEASUREMENT_SPECIFICATION.md`), Phase 17B (`docs/PHASE17B_BASELINE_INSTRUMENTATION_AUDIT.md`), Phase 17 Gap Analysis (`docs/PHASE17_RESEARCH_TO_EVIDENCE_GAP_ANALYSIS.md`), Phase 17C (`docs/PHASE17C_EVALUATOR_EVIDENCE_CONTRACT_DESIGN.md`).

---

## 1. Phase 17A Metric-to-Telemetry Mapping

Every Phase 17A metric mapped to its required telemetry, exact collection point, persistence location in `workspace/runs/<paper_id>.json`, and current missing fields:

| Phase 17A Metric | Required Telemetry | Collection Point (File & Symbol) | Persistence Location (`workspace/runs/<id>.json`) | Currently Missing / Gap |
|---|---|---|---|---|
| `G_score` | Untruncated `evidence_texts`, `evidence_block_ids`, `evidence_pages`, `question_text` | `PlanningAgent.run()` (`planning_agent.py`), `WritingAgent.run()` (`writing_agent.py`), `persist_run_diagnostics()` (`run_diagnostics.py`) | `plans[].sub_parts[].evidence_refs[]`, `questions[].sub_questions[].text` | `evidence_refs[].preview` capped at `160` chars; `evidence_roles` not yet recorded |
| `B_align` | Contracted `bloom`, `question_text`, evaluator `bloom_alignment`, independent human label | `EvaluationAgent.run()` (`evaluation_agent.py`), `QuestionNormalizer.run()` (`question_normalizer.py`) | `audit_report.verdicts[]`, `normalization_report.records[].subpart_assessments[]` | Independent human adjudication absent (`42` labels `PENDING`); evaluator `bloom_alignment` currently shares `EvaluationAgent` prompt |
| `D_shadow` | Per-subpart `original_difficulty`, `normalized_difficulty` | `QuestionNormalizer.run()` (`question_normalizer.py`) | `normalization_report.records[].subpart_assessments[]`, `telemetry.normalization.by_original_difficulty` | Unavailable for blocked slots (expected) |
| `C_score` | Full `question_text`, `text_truncated` | `WritingAgent.run()`, `run_diagnostics.py` | `questions[].sub_questions[].text`, `.text_truncated` | Qualitative rubric score requires human/offline audit |
| `Sol_score` | `original_solution_len`, `persisted_solution_len`, `solution_truncated` | `WritingAgent.run()`, `run_diagnostics.py` (`redact_secrets` / `_atomic_write_json`) | `questions[].sub_questions[].solution`, `.solution_truncated` | `6/56` (`10.7%`) truncated at `1200` chars without `original_solution_len`; must stay separate from question defects |
| `MS_valid` | `marking_scheme[]`, `marks` | `SubPart.validate()` (`contracts.py`), `run_diagnostics.py` | `questions[].sub_questions[].marking_scheme[]` | Criterion specificity requires qualitative audit |
| `Planned` / `Feasible` completion | `planned_slots`, `validated_slots`, `insufficient_l3_evidence_slots` | `PlanningAgent.run()`, `CheckingAgent` / `orchestrator.py` | `qa_report`, `telemetry.planning`, `telemetry.normalization.slot_accounting` | None (Available) |
| `Duplicate rate` (retry + terminal) | Per-attempt `DUPLICATE_QUESTION` rejections & matched `paper_texts` prefix | `WritingAgent._generate_subpart()` (`writing_agent.py` L250–259) | `writing_failures[]` (terminal only) | **Missing:** intermediate retries (`attempts 1..3`) that later pass or fail |
| `Refinement rate` | Per-slot & per-subpart repair attempts, `reason_in`, `reason_out`, `tier_used` | `RefinementAgent.run()` (`refinement_agent.py`) | `refinement_report.outcomes[]`, `telemetry.refinement` | **Missing:** intermediate repair candidates & `api_calls` count per slot |
| `API call efficiency` & `PROVIDER_INFRASTRUCTURE` | Per-call `provider`, `model`, `endpoint_name`, `attempt_idx`, `http_status`, `fallback_from`, `latency_ms` | `PooledAPIClient.call()` (`key_pool.py`), `APIClient.call()` (`api_client.py`) | **Not persisted** | **Missing:** `provider`, `model_name`, `writing_api_calls`, `refinement_api_calls`, `429`/fallback trace |
| `Latency` | Per-call `latency_ms` + per-agent `elapsed_seconds` (including `PlanningAgent`) | `orchestrator.py` + `PooledAPIClient.call()` | `telemetry.total_elapsed_seconds`, `writing`, `audit_report`, `refinement_report`, `normalization_report` | **Missing:** `telemetry.planning.elapsed_seconds` and per-call latency |

---

## 2. Per-Call Provider & Model Identity Contract (`PooledAPIClient` / `APIClient`)

In `backend/llm/key_pool.py`, `PooledAPIClient` rotates across heterogeneous endpoints (`nvidia_nim` -> `nvidia/nemotron-3.5-super-vl-120b-a12b`, `groq` -> `openai/gpt-oss-120b`). To record **what actually happened** rather than configured defaults:

### 2.1 `LLMCallEvent` Schema (Emitted per HTTP Request Attempt)
```json
{
  "call_id": "call_0001",
  "agent": "writing | evaluation | refinement | normalizer",
  "slot_id": "module_2_Q4",
  "subpart_label": "a",
  "attempt_idx": 1,
  "endpoint_name": "groq_1",
  "provider": "groq",
  "model_id": "openai/gpt-oss-120b",
  "is_vision": false,
  "temperature": 0.0,
  "http_status": 200,
  "outcome": "SUCCESS | RATE_LIMITED_429 | TIMEOUT | HTTP_ERROR | PARSE_ERROR",
  "fallback_from_endpoint": "nvidia_nim_1",
  "latency_ms": 1420,
  "prompt_chars": 2150,
  "response_chars": 640
}
```
- **Retry & Fallback Invariant:** If endpoint `nvidia_nim_1` returns `HTTP 429` and `PooledAPIClient` rotates to `groq_1`, **both** `LLMCallEvent`s (`RATE_LIMITED_429` on `nvidia_nim_1` and `SUCCESS` on `groq_1` with `fallback_from_endpoint="nvidia_nim_1"`) MUST be recorded. Never overwrite failed-attempt telemetry with the final fallback endpoint.
- **Agent Rollup:** `telemetry.<agent>.api_calls`, `telemetry.<agent>.providers_used` (distinct set), and `telemetry.<agent>.models_used` (distinct set) are derived directly from `LLMCallEvent`s.

---

## 3. Bounded Candidate-History & Solution-Truncation Telemetry

### 3.1 `CandidateAttemptRecord` (Bounded & Redacted)
Captured in `WritingAgent._generate_subpart()` and `RefinementAgent._repair_question()` for **both** accepted and rejected candidates:
- `agent`: `"writing" | "refinement"`
- `slot_id`, `subpart_label`, `attempt` (`1..max_attempts`)
- `llm_call_id`: foreign key to `LLMCallEvent.call_id`
- `status`: `"ACCEPTED" | "REJECTED"`
- `failure_code`: `None` | `"BLOOM_VALIDATION_FAILURE"` | `"DUPLICATE_QUESTION"` | `"FORMULA_GIVEAWAY"` | `"TOO_LENGTHY"` | `"SOURCE_TAG_LEAK"` | `"MULTIPLE_DIRECTIVES"` | `"COGNITIVE_DEMAND_MISMATCH"` | `"SCHEMA_VALIDATION_FAILURE"`
- `matched_duplicate_prefix`: `<= 120` chars (when `DUPLICATE_QUESTION`)
- `candidate_text_preview`: `<= 320` chars (secret-redacted via `redact_secrets()`)

### 3.2 Solution Integrity Telemetry
On each persisted `sub_questions[]` entry in `workspace/runs/<id>.json`:
- `original_solution_len`: `int` (character length *before* `redact_secrets` / `_atomic_write_json` truncation)
- `persisted_solution_len`: `int` (character length stored on disk)
- `solution_truncated`: `bool` (`persisted_solution_len < original_solution_len`)
- **Rule:** `SOLUTION_INCOMPLETE` (`solution_truncated == True`) must remain a separate telemetry/defect indicator and never be merged into question-quality failure counts.

---

## 4. Evaluation Provenance & Timing

### 4.1 Evaluation Provenance (`audit_report.evaluation_provenance`)
- `input_contract_version`: `"v1_topic_only"` (current) vs `"v2_evidence_grounded"` (Phase 17C design)
- `per_slot`: `{slot_id: {"subparts": [{"label": "a", "evidence_refs_supplied": [...], "evidence_roles": [...], "claim_level_refs_present": bool}]}}`
- `eval_llm_call_ids`: list of `LLMCallEvent.call_id`s executed by `EvaluationAgent`

### 4.2 Per-Agent Timing
Add `telemetry.planning.elapsed_seconds` (`PlanningAgent.run()`) alongside existing `writing`, `evaluation`, `refinement`, `normalization`, and `total_elapsed_seconds`.

---

## 5. Redaction, Payload Limits, Persistence & Backward Compatibility

1. **Redaction:** All `LLMCallEvent` and `CandidateAttemptRecord` strings pass through `redact_secrets()` (`run_diagnostics.py` L35–53); API keys, `Authorization` headers, and `gsk_` / `nvapi-` / `sk-` tokens are stripped before serialization.
2. **Payload Limits (`512 KiB` cap):**
   - `LLMCallEvent` list is compact (~250 bytes/call -> ~15 KiB for 60 calls).
   - `CandidateAttemptRecord` previews are capped at `320` chars (~25 KiB for 60 attempts).
   - In `_atomic_write_json()`, if `len(encoded) > 512 KiB`, trim `candidate_history` previews first (`320` -> `120` chars), **never** dropping `llm_call_events` (`provider`, `model_id`, `outcome`), `qa_report`, `writing_failures`, or `original_solution_len`.
3. **Atomic Persistence & Non-Breaking Failure Behavior:** Preserve `tmp_path` + `os.replace()` atomic write (`run_diagnostics.py` L125–127). Any serialization or telemetry error logs a warning and never aborts paper generation.
4. **Backward Compatibility:** All new JSON keys (`llm_call_events`, `candidate_history`, `evaluation_provenance`, `original_solution_len`, `persisted_solution_len`, `telemetry.planning.elapsed_seconds`) are additive and optional for consumers reading legacy traces.

---

## 6. Verification Test Specifications (For Future Implementation Phase)

1. **Actual vs. Default Provider/Model Test:** Mock `PooledAPIClient` with `[nvidia_nim_1, groq_1]` where `nvidia_nim_1` returns `HTTP 429` on `WritingAgent` attempt 1 and `groq_1` succeeds on attempt 2; assert `llm_call_events` records **both** events (`RATE_LIMITED_429` on `nvidia_nim_1` and `SUCCESS` on `groq_1` with `fallback_from_endpoint="nvidia_nim_1"`), rather than `APIConfig.from_env()` defaults.
2. **Candidate History & Retry Duplicate Test:** Mock `WritingAgent` returning a `DUPLICATE_QUESTION` on attempt 1 and a valid question on attempt 2; assert `candidate_history` records attempt 1 (`REJECTED`, `DUPLICATE_QUESTION`, `matched_duplicate_prefix`) and attempt 2 (`ACCEPTED`).
3. **Solution Truncation Accounting Test:** Pass a `2500`-char solution through `persist_run_diagnostics()`; assert `original_solution_len == 2500`, `persisted_solution_len < 2500`, and `solution_truncated is True`.
4. **Secret Redaction & `512 KiB` Trim Test:** Inject synthetic `gsk_...` / `nvapi-...` strings in candidate previews and force `> 512 KiB` payload; assert secrets are `[REDACTED]` and `llm_call_events` + `qa_report` survive trimming intact.

---

## 7. Metrics Remaining Impossible Until Human Adjudication

Even after Phase 17D observability is implemented, the following metrics **cannot** be calculated without independent human adjudication (keeping the `42` Phase 10 labels `PENDING`):
1. **True `B_align` (Semantic Bloom Cognitive Alignment):** Automated `verified_bloom` and `evaluate_cognitive_demand()` cannot serve as ground truth for their own accuracy.
2. **True `G_score` Accuracy & Groundedness Rate:** Automated evaluator verdicts (`EvaluationAgent`) cannot validate their own factual/source-grounding precision without human reference labels.
3. **`EVALUATION_FALSE_POSITIVE` & `EVALUATION_FALSE_NEGATIVE` Rates:** Measuring whether same-model or cross-provider evaluators catch generator errors requires human-adjudicated ground truth on a stratified sample.
4. **True `Sol_score` & Rubric Specificity (`MS_valid` qualitative quality):** Requires domain-expert review of mathematical/technical correctness beyond character length and mark summation.
