# Phase 17E — Read-Only Contract Integration Review

**Date:** 2026-12-06  
**Mode:** Strictly **READ-ONLY** integration review (zero production code changes, zero provider calls, zero generation runs, zero commits).  
**Scope:** Cross-check Phase 17C ([PHASE17C_EVALUATOR_EVIDENCE_CONTRACT_DESIGN.md](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION_API_SIDE_APP/docs/PHASE17C_EVALUATOR_EVIDENCE_CONTRACT_DESIGN.md)) and Phase 17D ([PHASE17D_OBSERVABILITY_CONTRACT_DESIGN.md](file:///c:/Users/Tarun%20J/OneDrive/Desktop/AION_API_SIDE_APP/docs/PHASE17D_OBSERVABILITY_CONTRACT_DESIGN.md)) against the actual `AION_API_SIDE_APP` codebase to identify contract conflicts and verify implementation readiness without altering generation behavior.

---

## 1. Contract Conflicts & Integration Gaps Identified

| # | Conflict / Gap | Actual Code Location | Phase 17C / 17D Design Assumption | Required Resolution Before Implementation |
|---|---|---|---|---|
| **C1** | **`PooledAPIClient.call()` & `APIClient.call()` return bare `str` with no agent/slot metadata** | `backend/llm/key_pool.py` (`PooledAPIClient.call`, L304–311); `backend/llm/api_client.py` (`APIClient.call`, L154–161) | Phase 17D assumes `LLMCallEvent` captures `agent`, `slot_id`, `subpart_label`, `endpoint_name`, `provider`, `model_id` per HTTP attempt. | Keep `.call(...) -> str` signature backwards-compatible for existing `FakeClient` unit tests; pass optional `call_meta` / `contextvars`-scoped per-run telemetry sink so mock clients in the `131` tests require zero changes. |
| **C2** | **Two distinct retry levels need `logical_call_id` + distinct attempt records** | `key_pool.py` L317–359 (`for _ in range(max_tries)` transport failover) vs. `writing_agent.py` L173 (`for attempt in range(1, max_attempts+1)` semantic retry) | Phase 17D initially used a single `call_id` + `attempt_idx`. | Every transport attempt (`429`, timeout, failover) and semantic retry must emit a **distinct attempt record** (`attempt_record_id`) while sharing a **`logical_call_id`** across transport retries of the same `client.call()` invocation. |
| **C3** | **`_atomic_write_json()` `512 KiB` fallback silently drops critical telemetry** | `backend/diagnostics/run_diagnostics.py` (`_atomic_write_json`, L88–124) | Phase 17D assumed trimming `candidate_text_preview` would keep payloads `< 512 KiB`. | In L113–123, if trimmed JSON still exceeds `512 KiB`, `run_diagnostics.py` drops `audit_report`, `refinement_report`, `normalization_report`, and `telemetry` into a 7-key `minimal` dict. **Must** replace with deterministic priority-tiered trimming that retains critical failure & provider-selection events, candidate rejection/retry evidence, `original_solution_len`, and records `dropped_telemetry_counts` + `truncation_indicators`. |
| **C4** | **`EvaluationAgent` 1-call batch prompt vs. Phase 17C `evidence_texts` payload size** | `backend/agents/evaluation_agent.py` (`EvaluationAgent.run`, L93–135) | Phase 17C proposes sending up to `3` `evidence_texts` (`<= 1200` chars each) per subpart (`~72,000` chars for `20` subparts in 1 call). | Sending all `20` subparts + `60` evidence passages in 1 batch call risks context/output truncation and JSON parse degradation. Batch by **slot or module** (`<= 2` slots / `<= 4` subparts per call) while keeping `SlotVerdict` backward-compatible via optional `subpart_evaluations`. |
| **C5** | **`SubPartPlan.evidence_block_ids` nested-tuple shape vs. flat `list[str]`** | `backend/agents/contracts.py` (L33–36: `evidence_block_ids: Tuple[Tuple[str, ...], ...]`, `evidence_pages: Tuple[Tuple[int, ...], ...]`) | Phase 17C Section 2 drafted `evidence_refs: list[str]` and `evidence_pages: list[int]`. | Align `SubPartEvaluationInput` to `List[List[str]]` / `List[List[int]]` so reconstructed multi-block procedures (e.g., `["tb_82", "tb_83", "tb_84", "tb_85"]`) keep 1:1 constituent provenance. |
| **C6** | **Gate asymmetry across `WritingAgent`, `EvaluationAgent`, and `RefinementAgent`** | `writing_agent.py` (`_FORMULA_GIVEAWAY_RE`, `TOO_LENGTHY`), `evaluation_agent.py` (L52–76), `refinement_agent.py` (L120–160) | Phase 17C/17D assume uniform contract enforcement across generation and repair. | `RefinementAgent` repairs do not currently re-check `_FORMULA_GIVEAWAY_RE` or `TOO_LENGTHY` (`> 110` words); align deterministic post-repair checks when Phase 17C/17D are implemented. |

---

## 2. Revised `512 KiB` Protection & Retry-ID Specification (Addressing Review Correction)

1. **Shared Logical Call ID + Distinct Attempt Records:**
   - `WritingAgent` / `EvaluationAgent` / `RefinementAgent` / `QuestionNormalizer` open a `logical_call_id` (`"lcall_0001"`) for each `self._client.call(...)` invocation.
   - Inside `PooledAPIClient.call()`, every HTTP attempt (`1..max_tries`) emits a distinct `LLMCallEvent` with `attempt_record_id` (`"att_0001"`), `logical_call_id`, `transport_attempt_idx`, `endpoint_name`, `provider`, `model_id`, `http_status`, `outcome`, `fallback_from_endpoint`, and `latency_ms`.
   - `CandidateAttemptRecord` (`WritingAgent` / `RefinementAgent`) links to `logical_call_id` and records `agent_attempt_idx` (`1..3`).
2. **Deterministic `512 KiB` Trimming Priority (No Silent Telemetry Loss):**
   - **Priority 1 (Never Drop):** `paper_id`, `qa_report`, `writing_failures`, `llm_call_events` (critical failure & provider-selection events), `candidate_history` (rejection/retry codes, `logical_call_id`, `matched_duplicate_prefix`), `original_solution_len` / `persisted_solution_len`, `truncation_indicators`, and `dropped_telemetry_counts`.
   - **Priority 2 (Compress Previews):** Truncate `candidate_text_preview` (`320` -> `120` chars), `questions[].solution` (`1200` -> `200` chars), and `plans[].sub_parts[].evidence_texts` (`120` chars).
   - **Priority 3 (Drop Redundant Bulk):** Drop `normalization_report.records[].syllabus_evidence_examined` and `repaired_questions` duplicates while incrementing `dropped_telemetry_counts["syllabus_evidence_examined"]`.

---

## 3. Implementation Readiness & Behavior-Preservation Check

- **Can Phase 17D (Observability) be implemented without changing existing generation behavior?**
  - **Yes**, provided **C1**, **C2**, and **C3** are applied: keeping `call(...) -> str` unchanged preserves all `131` existing tests and zero-change generation behavior, while recording actual `PooledAPIClient` routing, retries, and solution lengths.
- **Can Phase 17C (Evidence-Aware Evaluation) be implemented without changing existing generation behavior?**
  - **Conditional:** Adding `evidence_texts` to `EvaluationAgent` *intentionally* changes `EvaluationAgent` verdicts (the goal of fixing evidence blindness), so **Phase 17D observability must land first**, followed by offline/replay validation on the Phase 16F cohort (`paper_df2b532ad935`, `paper_b6265effd6ab`, `paper_2f2189ff8729`) and independent human adjudication before enabling live `EvaluationAgent` gating changes.

---

## 4. Verdict

**`READY FOR PHASE 17D IMPLEMENTATION (WITH C1–C3 RESOLUTIONS); DEFER PHASE 17C LIVE GATING UNTIL OBSERVABILITY + HUMAN ADJUDICATION ARE IN PLACE.`**
