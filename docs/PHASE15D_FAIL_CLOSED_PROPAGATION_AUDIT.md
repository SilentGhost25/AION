# Phase 15D — Fail-Closed Propagation Audit

## 1. End-to-End Trace (`module_2_Q4` in `paper_109367359c32`)

| Stage | Observed Behavior | Status |
| --- | --- | --- |
| 1. `PlanningAgent` | Sets `planning_insufficient=True`, `planning_failure_detail="Module 2 lacks sufficient L3 procedural or quantitative evidence for module_2_Q4."`, preserves `bloom="L3"`, `co="CO2"`, and `evidence_refs`. | Verified |
| 2. `WritingAgent` | Checks `plan.planning_insufficient` before calling LLM; emits `SlotFailure("module_2_Q4", "INSUFFICIENT_L3_EVIDENCE", ...)`; `0` LLM calls made for `module_2_Q4`. | Verified |
| 3. `AgentOrchestrator` | Preserves `context.writing_failures` and passes `context.plans` to `QuestionNormalizer`. | Verified |
| 4. `QuestionNormalizer` | Accounts for `module_2_Q4` in `slot_accounting` as `"GENERATION_FAILED"` (`planned: 10, assessed: 9, GENERATION_FAILED: 1`); `enable_rewrite=False`. | Verified |
| 5. `/api/regenerate-slot` | **Gap Found & Fixed (`backend/app.py`)**: Previously bypassed `planning_insufficient` and called `writer._generate_subpart()`. Now rejects `plan.planning_insufficient` at **`HTTP 422`** (`failure_code: "INSUFFICIENT_L3_EVIDENCE"`, `llm_reached: False`, `rejection_stage: "PLANNING_EVIDENCE_INSUFFICIENCY"`). | Fixed & Verified |
| 6. `run_diagnostics.py` | Persists `writing_failures` (`INSUFFICIENT_L3_EVIDENCE`), `plans`, `questions` (`9` generated, `Q4` absent), and `regeneration_attempts` to `workspace/runs/paper_109367359c32.json`. | Verified |
| 7. `CheckingAgent` & `ExportGate` | `CheckingAgent` marks `BLOCKED` (`["WRITING_FAILURES", "MISSING_EXPECTED_SLOT:module_2_Q4"]`); `export_eligible: False`; `/api/download/pdf` returns **`HTTP 403`**. | Verified |

---

## 2. Regression & Invariant Verification
- **Full Pytest Suite**: **111 passed, 0 failed** in `3.13s` (including `tests/test_phase15d_audit.py` covering all 10 required audit cases, `test_phase15b_planning_suitability.py` for `BEC714A`, and `test_evaluation_subpart_topics.py` for `BAD601`).
- **Normalizer Lock**: `QuestionNormalizer()._enable_rewrite is False`.
- **Human Labels**: All `42` rows in `docs/VTU_NORMALIZER_PHASE10_HUMAN_LABELS.csv` remain `PENDING`.
- **Original `AION` Isolation**: `HEAD` = `207e3278`, clean `git status --short`.

---

## 3. Final Verdict

**`PASS`** *(Source feasibility decisions for Module 2 vs. Module 3 and end-to-end fail-closed propagation are verified; `BAD402` remains honestly `BLOCKED` at `module_2_Q4` due to Module 2's historical-only source content).*
