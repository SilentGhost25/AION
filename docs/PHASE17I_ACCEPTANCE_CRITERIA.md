# Phase 17I — Acceptance Criteria

**Date:** 2026-12-06  
**Gating Rule:** Implementation of Workstreams A–D may only begin after explicit user approval of `PHASE17I_REMEDIATION_DESIGN.md`.

---

## Implementation & Verification Acceptance Criteria

1. **Zero Regression on Existing Baseline**
   - All `154` existing tests pass unchanged (`python -B -m pytest tests -p no:cacheprovider -q`).
   - All new Phase 17I regression tests (`test_a1..a4`, `test_b1..b4`, `test_c1..c3`, `test_d1..d2`) pass.
2. **Strict Invariants Preserved**
   - Original `AION` untouched at `207e3278`.
   - `QuestionNormalizer()._enable_rewrite == False`.
   - Bloom validator (`backend/bloom/validator.py`) and deduplication thresholds (`0.58` sibling, `0.73` paper) unchanged.
   - `42` Phase 10 human adjudication labels remain `PENDING`.
   - `BAD601` `module_3_Q5` and `BAD402` `module_2_Q4` remain fail-closed (`INSUFFICIENT_L3_EVIDENCE`).
3. **Post-Implementation Live Verification Gate (After Approval & Code Edits)**
   - Re-run targeted controlled live validation on the affected cohort (`BEC714A` SEE, `BAD402` SEE, `BAD601` IAT1) and verify via Phase 17F telemetry that:
     - `EvaluationAgent` provenance shows `17I-v2-evidence-aware` (`evidence_text_supplied=True`).
     - `PlanningAgent` no longer assigns sentence-fragment topics or identical evidence across all 3 subparts of `BEC714A` SEE `module_2_Q4`.
     - `WritingAgent` L3 subparts open with approved L3 verbs rather than `"Consider..."` / `"Given..."` / `"A..."`.
     - Diagnostic JSON distinguishes `original_solution_len`, `persisted_solution_len`, and `diagnostic_preview_len`.
4. **Honesty Boundary**
   - Automated evaluation `PASS` under `17I-v2-evidence-aware` establishes evidence grounding/consistency, **not** independent human factual correctness.
